//! Linguagem de Scripting Real + VM Sandboxed com Call Frames, Recursão, Arrays e Fuel Metering (pure std).
//! - Suporta tanto o compilador leve `compile_mini_script` (retrocompatível) quanto a linguagem
//!   estruturada completa `compile_script`: `fn`, recursão, `let`, `if`/`else`, `while`, `return`,
//!   expressões com precedência de operadores, arrays `[...]`, indexação `a[i]`, strings e FFI host.

use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub enum ScriptValue {
    Null,
    Bool(bool),
    Num(f64),
    Text(String),
    Array(Vec<ScriptValue>),
}

impl ScriptValue {
    pub fn as_num(&self) -> Result<f64, ScriptError> {
        match self {
            ScriptValue::Num(n) => Ok(*n),
            _ => Err(ScriptError::TypeError),
        }
    }
    pub fn as_bool(&self) -> bool {
        match self {
            ScriptValue::Bool(b) => *b,
            ScriptValue::Num(n) => *n != 0.0,
            ScriptValue::Text(s) => !s.is_empty(),
            ScriptValue::Array(v) => !v.is_empty(),
            ScriptValue::Null => false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScriptError {
    OutOfFuel,
    StackUnderflow,
    StackOverflow,
    TypeError,
    IndexOutOfBounds,
    UnknownHostFn(String),
    UnknownFunction(String),
    DivideByZero,
    CompileError(String),
}

#[derive(Clone, Debug)]
pub enum Op {
    Push(ScriptValue),
    Load(String),
    Store(String),
    LoadLocal(usize),
    StoreLocal(usize),
    Pop,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Neg,
    Lt,
    Gt,
    Eq,
    Neq,
    Not,
    MakeArray(usize),
    IndexGet,
    IndexSet,
    ArrayLen,
    Jump(usize),
    JumpIfFalse(usize),
    CallFn { name: String, argc: usize },
    Return,
    CallHost { name: String, argc: usize },
    Halt,
}

#[derive(Clone, Debug)]
pub struct CompiledFn {
    pub params: usize,
    pub locals: usize,
    pub code: Vec<Op>,
}

#[derive(Clone, Debug, Default)]
pub struct ScriptProgram {
    pub functions: BTreeMap<String, CompiledFn>,
    pub main: CompiledFn,
}

impl Default for CompiledFn {
    fn default() -> Self {
        Self { params: 0, locals: 0, code: Vec::new() }
    }
}

type HostFn = Box<dyn Fn(&[ScriptValue]) -> Result<ScriptValue, ScriptError> + Send + Sync>;

struct Frame<'a> {
    code: &'a [Op],
    pc: usize,
    locals: Vec<ScriptValue>,
}

/// Máquina virtual determinística com call frames, recursão e contador de combustível (`fuel`).
#[derive(Default)]
pub struct ScriptVm {
    globals: BTreeMap<String, ScriptValue>,
    host_fns: BTreeMap<String, HostFn>,
}

impl ScriptVm {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn set_global(&mut self, name: &str, val: ScriptValue) {
        self.globals.insert(name.to_string(), val);
    }
    pub fn get_global(&self, name: &str) -> Option<&ScriptValue> {
        self.globals.get(name)
    }
    pub fn snapshot_globals(&self) -> BTreeMap<String, ScriptValue> {
        self.globals.clone()
    }
    pub fn restore_globals(&mut self, snap: BTreeMap<String, ScriptValue>) {
        self.globals = snap;
    }
    pub fn register_host<F>(&mut self, name: &str, f: F)
    where
        F: Fn(&[ScriptValue]) -> Result<ScriptValue, ScriptError> + Send + Sync + 'static,
    {
        self.host_fns.insert(name.to_string(), Box::new(f));
    }
    pub fn run(&mut self, code: &[Op], fuel: u64) -> Result<ScriptValue, ScriptError> {
        let prog = ScriptProgram {
            functions: BTreeMap::new(),
            main: CompiledFn { params: 0, locals: 0, code: code.to_vec() },
        };
        self.eval_program(&prog, fuel)
    }
    pub fn eval_program(&mut self, prog: &ScriptProgram, mut fuel: u64) -> Result<ScriptValue, ScriptError> {
        let mut stack: Vec<ScriptValue> = Vec::with_capacity(64);
        let mut frames = vec![Frame {
            code: &prog.main.code,
            pc: 0,
            locals: vec![ScriptValue::Null; prog.main.locals],
        }];

        while let Some(frame) = frames.last_mut() {
            if frame.pc >= frame.code.len() {
                frames.pop();
                if !frames.is_empty() {
                    stack.push(ScriptValue::Null);
                }
                continue;
            }
            if fuel == 0 {
                return Err(ScriptError::OutOfFuel);
            }
            fuel -= 1;
            let op = &frame.code[frame.pc];
            frame.pc += 1;

            match op {
                Op::Push(v) => stack.push(v.clone()),
                Op::Pop => {
                    let _ = stack.pop();
                }
                Op::Load(k) => stack.push(self.globals.get(k).cloned().unwrap_or(ScriptValue::Null)),
                Op::Store(k) => {
                    let v = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                    self.globals.insert(k.clone(), v);
                }
                Op::LoadLocal(slot) => {
                    stack.push(frame.locals.get(*slot).cloned().unwrap_or(ScriptValue::Null));
                }
                Op::StoreLocal(slot) => {
                    let v = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                    if *slot >= frame.locals.len() {
                        frame.locals.resize(*slot + 1, ScriptValue::Null);
                    }
                    frame.locals[*slot] = v;
                }
                Op::Add => {
                    let b = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                    let a = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                    match (a, b) {
                        (ScriptValue::Num(x), ScriptValue::Num(y)) => stack.push(ScriptValue::Num(x + y)),
                        (ScriptValue::Text(mut x), ScriptValue::Text(y)) => {
                            x.push_str(&y);
                            stack.push(ScriptValue::Text(x));
                        }
                        _ => return Err(ScriptError::TypeError),
                    }
                }
                Op::Sub => {
                    let b = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()?;
                    let a = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()?;
                    stack.push(ScriptValue::Num(a - b));
                }
                Op::Mul => {
                    let b = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()?;
                    let a = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()?;
                    stack.push(ScriptValue::Num(a * b));
                }
                Op::Div => {
                    let b = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()?;
                    let a = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()?;
                    if b.abs() < 1e-12 {
                        return Err(ScriptError::DivideByZero);
                    }
                    stack.push(ScriptValue::Num(a / b));
                }
                Op::Mod => {
                    let b = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()?;
                    let a = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()?;
                    if b.abs() < 1e-12 {
                        return Err(ScriptError::DivideByZero);
                    }
                    stack.push(ScriptValue::Num(a % b));
                }
                Op::Neg => {
                    let a = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()?;
                    stack.push(ScriptValue::Num(-a));
                }
                Op::Lt => {
                    let b = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()?;
                    let a = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()?;
                    stack.push(ScriptValue::Bool(a < b));
                }
                Op::Gt => {
                    let b = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()?;
                    let a = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()?;
                    stack.push(ScriptValue::Bool(a > b));
                }
                Op::Eq => {
                    let b = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                    let a = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                    stack.push(ScriptValue::Bool(a == b));
                }
                Op::Neq => {
                    let b = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                    let a = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                    stack.push(ScriptValue::Bool(a != b));
                }
                Op::Not => {
                    let a = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                    stack.push(ScriptValue::Bool(!a.as_bool()));
                }
                Op::MakeArray(n) => {
                    if stack.len() < *n {
                        return Err(ScriptError::StackUnderflow);
                    }
                    let split = stack.len() - *n;
                    let elems = stack.split_off(split);
                    stack.push(ScriptValue::Array(elems));
                }
                Op::IndexGet => {
                    let idx = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()? as usize;
                    let arr = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                    match arr {
                        ScriptValue::Array(v) => {
                            let val = v.get(idx).cloned().ok_or(ScriptError::IndexOutOfBounds)?;
                            stack.push(val);
                        }
                        _ => return Err(ScriptError::TypeError),
                    }
                }
                Op::IndexSet => {
                    let val = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                    let idx = stack.pop().ok_or(ScriptError::StackUnderflow)?.as_num()? as usize;
                    let arr = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                    match arr {
                        ScriptValue::Array(mut v) => {
                            if idx >= v.len() {
                                return Err(ScriptError::IndexOutOfBounds);
                            }
                            v[idx] = val;
                            stack.push(ScriptValue::Array(v));
                        }
                        _ => return Err(ScriptError::TypeError),
                    }
                }
                Op::ArrayLen => {
                    let arr = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                    match arr {
                        ScriptValue::Array(v) => stack.push(ScriptValue::Num(v.len() as f64)),
                        ScriptValue::Text(s) => stack.push(ScriptValue::Num(s.len() as f64)),
                        _ => return Err(ScriptError::TypeError),
                    }
                }
                Op::Jump(target) => {
                    frame.pc = *target;
                }
                Op::JumpIfFalse(target) => {
                    let cond = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                    if !cond.as_bool() {
                        frame.pc = *target;
                    }
                }
                Op::CallFn { name, argc } => {
                    if let Some(fdef) = prog.functions.get(name) {
                        if frames.len() >= 64 {
                            return Err(ScriptError::StackOverflow);
                        }
                        if stack.len() < *argc {
                            return Err(ScriptError::StackUnderflow);
                        }
                        let split = stack.len() - *argc;
                        let args = stack.split_off(split);
                        let mut locals = vec![ScriptValue::Null; fdef.locals.max(*argc)];
                        for (i, a) in args.into_iter().enumerate() {
                            locals[i] = a;
                        }
                        frames.push(Frame { code: &fdef.code, pc: 0, locals });
                    } else if name == "len" && *argc == 1 {
                        let arr = stack.pop().ok_or(ScriptError::StackUnderflow)?;
                        match arr {
                            ScriptValue::Array(v) => stack.push(ScriptValue::Num(v.len() as f64)),
                            ScriptValue::Text(s) => stack.push(ScriptValue::Num(s.len() as f64)),
                            _ => return Err(ScriptError::TypeError),
                        }
                    } else if let Some(host) = self.host_fns.get(name) {
                        if stack.len() < *argc {
                            return Err(ScriptError::StackUnderflow);
                        }
                        let split = stack.len() - *argc;
                        let args = stack.split_off(split);
                        stack.push(host(&args)?);
                    } else {
                        return Err(ScriptError::UnknownFunction(name.clone()));
                    }
                }
                Op::Return => {
                    let ret = stack.pop().unwrap_or(ScriptValue::Null);
                    frames.pop();
                    if frames.is_empty() {
                        return Ok(ret);
                    }
                    stack.push(ret);
                }
                Op::CallHost { name, argc } => {
                    if stack.len() < *argc {
                        return Err(ScriptError::StackUnderflow);
                    }
                    let split = stack.len() - *argc;
                    let args = stack.split_off(split);
                    let f = self
                        .host_fns
                        .get(name)
                        .ok_or_else(|| ScriptError::UnknownHostFn(name.clone()))?;
                    stack.push(f(&args)?);
                }
                Op::Halt => break,
            }
        }
        Ok(stack.pop().unwrap_or(ScriptValue::Null))
    }
}

// ---------- Lexer + Parser Recursivo Descendente + Compilador AST ----------

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Str(String),
    Ident(String),
    Fn,
    Let,
    If,
    Else,
    While,
    Return,
    True,
    False,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Eq,
    EqEq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Bang,
    AndAnd,
    OrOr,
}

fn lex(src: &str) -> Result<Vec<Tok>, ScriptError> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        if b[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b[i] == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match b[i] {
            b'(' => { out.push(Tok::LParen); i += 1; }
            b')' => { out.push(Tok::RParen); i += 1; }
            b'{' => { out.push(Tok::LBrace); i += 1; }
            b'}' => { out.push(Tok::RBrace); i += 1; }
            b'[' => { out.push(Tok::LBracket); i += 1; }
            b']' => { out.push(Tok::RBracket); i += 1; }
            b',' => { out.push(Tok::Comma); i += 1; }
            b';' => { out.push(Tok::Semi); i += 1; }
            b'+' => { out.push(Tok::Plus); i += 1; }
            b'-' => { out.push(Tok::Minus); i += 1; }
            b'*' => { out.push(Tok::Star); i += 1; }
            b'/' => { out.push(Tok::Slash); i += 1; }
            b'%' => { out.push(Tok::Percent); i += 1; }
            b'=' if b.get(i + 1) == Some(&b'=') => { out.push(Tok::EqEq); i += 2; }
            b'=' => { out.push(Tok::Eq); i += 1; }
            b'!' if b.get(i + 1) == Some(&b'=') => { out.push(Tok::Neq); i += 2; }
            b'!' => { out.push(Tok::Bang); i += 1; }
            b'<' if b.get(i + 1) == Some(&b'=') => { out.push(Tok::Le); i += 2; }
            b'<' => { out.push(Tok::Lt); i += 1; }
            b'>' if b.get(i + 1) == Some(&b'=') => { out.push(Tok::Ge); i += 2; }
            b'>' => { out.push(Tok::Gt); i += 1; }
            b'&' if b.get(i + 1) == Some(&b'&') => { out.push(Tok::AndAnd); i += 2; }
            b'|' if b.get(i + 1) == Some(&b'|') => { out.push(Tok::OrOr); i += 2; }
            b'"' => {
                i += 1;
                let mut s = String::new();
                while i < b.len() && b[i] != b'"' {
                    s.push(b[i] as char);
                    i += 1;
                }
                if i >= b.len() {
                    return Err(ScriptError::CompileError("string nao fechada".into()));
                }
                i += 1;
                out.push(Tok::Str(s));
            }
            c if c.is_ascii_digit() => {
                let st = i;
                while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                    i += 1;
                }
                let n = std::str::from_utf8(&b[st..i])
                    .unwrap()
                    .parse::<f64>()
                    .map_err(|_| ScriptError::CompileError("numero".into()))?;
                out.push(Tok::Num(n));
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let st = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                let kw = std::str::from_utf8(&b[st..i]).unwrap();
                out.push(match kw {
                    "fn" => Tok::Fn,
                    "let" => Tok::Let,
                    "if" => Tok::If,
                    "else" => Tok::Else,
                    "while" => Tok::While,
                    "return" => Tok::Return,
                    "true" => Tok::True,
                    "false" => Tok::False,
                    _ => Tok::Ident(kw.to_string()),
                });
            }
            c => return Err(ScriptError::CompileError(format!("caractere invalido: {}", c as char))),
        }
    }
    Ok(out)
}

struct Compiler {
    toks: Vec<Tok>,
    pos: usize,
    locals: Option<BTreeMap<String, usize>>,
}

impl Compiler {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }
    fn expect(&mut self, expected: &Tok) -> Result<(), ScriptError> {
        match self.next() {
            Some(ref t) if t == expected => Ok(()),
            other => Err(ScriptError::CompileError(format!("esperava {expected:?}, obteve {other:?}"))),
        }
    }
    fn compile_program(&mut self) -> Result<ScriptProgram, ScriptError> {
        let mut prog = ScriptProgram::default();
        while self.peek().is_some() {
            if self.peek() == Some(&Tok::Fn) {
                let (name, fdef) = self.parse_fn()?;
                prog.functions.insert(name, fdef);
            } else {
                self.parse_stmt(&mut prog.main.code)?;
            }
        }
        Ok(prog)
    }
    fn parse_fn(&mut self) -> Result<(String, CompiledFn), ScriptError> {
        self.expect(&Tok::Fn)?;
        let name = match self.next() {
            Some(Tok::Ident(s)) => s,
            _ => return Err(ScriptError::CompileError("nome de funcao".into())),
        };
        self.expect(&Tok::LParen)?;
        let mut locals = BTreeMap::new();
        let mut params = 0usize;
        if self.peek() != Some(&Tok::RParen) {
            loop {
                let p = match self.next() {
                    Some(Tok::Ident(s)) => s,
                    _ => return Err(ScriptError::CompileError("parametro".into())),
                };
                locals.insert(p, params);
                params += 1;
                if self.peek() == Some(&Tok::Comma) {
                    self.next();
                } else {
                    break;
                }
            }
        }
        self.expect(&Tok::RParen)?;
        let prev_locals = self.locals.replace(locals);
        let mut code = Vec::new();
        self.parse_block(&mut code)?;
        let total_locals = self.locals.as_ref().map(|m| m.len()).unwrap_or(params);
        self.locals = prev_locals;
        Ok((name, CompiledFn { params, locals: total_locals, code }))
    }
    fn parse_block(&mut self, ops: &mut Vec<Op>) -> Result<(), ScriptError> {
        self.expect(&Tok::LBrace)?;
        while self.peek().is_some() && self.peek() != Some(&Tok::RBrace) {
            self.parse_stmt(ops)?;
        }
        self.expect(&Tok::RBrace)
    }
    fn parse_stmt(&mut self, ops: &mut Vec<Op>) -> Result<(), ScriptError> {
        match self.peek() {
            Some(Tok::Let) => {
                self.next();
                let name = match self.next() {
                    Some(Tok::Ident(s)) => s,
                    _ => return Err(ScriptError::CompileError("ident em let".into())),
                };
                self.expect(&Tok::Eq)?;
                self.parse_expr(ops)?;
                if self.peek() == Some(&Tok::Semi) {
                    self.next();
                }
                if let Some(ref mut locs) = self.locals {
                    let next_id = locs.len();
                    let slot = *locs.entry(name).or_insert(next_id);
                    ops.push(Op::StoreLocal(slot));
                } else {
                    ops.push(Op::Store(name));
                }
            }
            Some(Tok::If) => {
                self.next();
                self.parse_expr(ops)?;
                let jf = ops.len();
                ops.push(Op::JumpIfFalse(0));
                self.parse_block(ops)?;
                if self.peek() == Some(&Tok::Else) {
                    self.next();
                    let jend = ops.len();
                    ops.push(Op::Jump(0));
                    let else_pos = ops.len();
                    ops[jf] = Op::JumpIfFalse(else_pos);
                    if self.peek() == Some(&Tok::If) {
                        self.parse_stmt(ops)?;
                    } else {
                        self.parse_block(ops)?;
                    }
                    let end = ops.len();
                    ops[jend] = Op::Jump(end);
                } else {
                    let end = ops.len();
                    ops[jf] = Op::JumpIfFalse(end);
                }
            }
            Some(Tok::While) => {
                self.next();
                let start = ops.len();
                self.parse_expr(ops)?;
                let jf = ops.len();
                ops.push(Op::JumpIfFalse(0));
                self.parse_block(ops)?;
                ops.push(Op::Jump(start));
                let after = ops.len();
                ops[jf] = Op::JumpIfFalse(after);
            }
            Some(Tok::Return) => {
                self.next();
                if self.peek() != Some(&Tok::Semi) && self.peek() != Some(&Tok::RBrace) {
                    self.parse_expr(ops)?;
                } else {
                    ops.push(Op::Push(ScriptValue::Null));
                }
                if self.peek() == Some(&Tok::Semi) {
                    self.next();
                }
                ops.push(Op::Return);
            }
            Some(Tok::Ident(_)) if self.toks.get(self.pos + 1) == Some(&Tok::Eq) => {
                let name = match self.next() {
                    Some(Tok::Ident(s)) => s,
                    _ => unreachable!(),
                };
                self.next(); // '='
                self.parse_expr(ops)?;
                if self.peek() == Some(&Tok::Semi) {
                    self.next();
                }
                if let Some(slot) = self.locals.as_ref().and_then(|m| m.get(&name).copied()) {
                    ops.push(Op::StoreLocal(slot));
                } else {
                    ops.push(Op::Store(name));
                }
            }
            _ => {
                self.parse_expr(ops)?;
                if self.peek() == Some(&Tok::Semi) {
                    self.next();
                    ops.push(Op::Pop);
                }
            }
        }
        Ok(())
    }
    fn parse_expr(&mut self, ops: &mut Vec<Op>) -> Result<(), ScriptError> {
        self.parse_or(ops)
    }
    fn parse_or(&mut self, ops: &mut Vec<Op>) -> Result<(), ScriptError> {
        self.parse_and(ops)?;
        while self.peek() == Some(&Tok::OrOr) {
            self.next();
            let j_try_rhs = ops.len();
            ops.push(Op::JumpIfFalse(0));
            ops.push(Op::Push(ScriptValue::Bool(true)));
            let j_done = ops.len();
            ops.push(Op::Jump(0));
            ops[j_try_rhs] = Op::JumpIfFalse(ops.len());
            self.parse_and(ops)?;
            ops[j_done] = Op::Jump(ops.len());
        }
        Ok(())
    }
    fn parse_and(&mut self, ops: &mut Vec<Op>) -> Result<(), ScriptError> {
        self.parse_eq(ops)?;
        while self.peek() == Some(&Tok::AndAnd) {
            self.next();
            let j_false = ops.len();
            ops.push(Op::JumpIfFalse(0));
            self.parse_eq(ops)?;
            let j_done = ops.len();
            ops.push(Op::Jump(0));
            ops[j_false] = Op::JumpIfFalse(ops.len());
            ops.push(Op::Push(ScriptValue::Bool(false)));
            ops[j_done] = Op::Jump(ops.len());
        }
        Ok(())
    }
    fn parse_eq(&mut self, ops: &mut Vec<Op>) -> Result<(), ScriptError> {
        self.parse_cmp(ops)?;
        while matches!(self.peek(), Some(Tok::EqEq | Tok::Neq)) {
            let t = self.next().unwrap();
            self.parse_cmp(ops)?;
            ops.push(if t == Tok::EqEq { Op::Eq } else { Op::Neq });
        }
        Ok(())
    }
    fn parse_cmp(&mut self, ops: &mut Vec<Op>) -> Result<(), ScriptError> {
        self.parse_term(ops)?;
        while matches!(self.peek(), Some(Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge)) {
            let t = self.next().unwrap();
            self.parse_term(ops)?;
            match t {
                Tok::Lt => ops.push(Op::Lt),
                Tok::Gt => ops.push(Op::Gt),
                Tok::Le => { ops.push(Op::Gt); ops.push(Op::Not); }
                Tok::Ge => { ops.push(Op::Lt); ops.push(Op::Not); }
                _ => unreachable!(),
            }
        }
        Ok(())
    }
    fn parse_term(&mut self, ops: &mut Vec<Op>) -> Result<(), ScriptError> {
        self.parse_factor(ops)?;
        while matches!(self.peek(), Some(Tok::Plus | Tok::Minus)) {
            let t = self.next().unwrap();
            self.parse_factor(ops)?;
            ops.push(if t == Tok::Plus { Op::Add } else { Op::Sub });
        }
        Ok(())
    }
    fn parse_factor(&mut self, ops: &mut Vec<Op>) -> Result<(), ScriptError> {
        self.parse_unary(ops)?;
        while matches!(self.peek(), Some(Tok::Star | Tok::Slash | Tok::Percent)) {
            let t = self.next().unwrap();
            self.parse_unary(ops)?;
            ops.push(match t {
                Tok::Star => Op::Mul,
                Tok::Slash => Op::Div,
                _ => Op::Mod,
            });
        }
        Ok(())
    }
    fn parse_unary(&mut self, ops: &mut Vec<Op>) -> Result<(), ScriptError> {
        match self.peek() {
            Some(Tok::Minus) => {
                self.next();
                self.parse_unary(ops)?;
                ops.push(Op::Neg);
                Ok(())
            }
            Some(Tok::Bang) => {
                self.next();
                self.parse_unary(ops)?;
                ops.push(Op::Not);
                Ok(())
            }
            _ => self.parse_postfix(ops),
        }
    }
    fn parse_postfix(&mut self, ops: &mut Vec<Op>) -> Result<(), ScriptError> {
        self.parse_primary(ops)?;
        while self.peek() == Some(&Tok::LBracket) {
            self.next();
            self.parse_expr(ops)?;
            self.expect(&Tok::RBracket)?;
            ops.push(Op::IndexGet);
        }
        Ok(())
    }
    fn parse_primary(&mut self, ops: &mut Vec<Op>) -> Result<(), ScriptError> {
        match self.next() {
            Some(Tok::Num(n)) => ops.push(Op::Push(ScriptValue::Num(n))),
            Some(Tok::Str(s)) => ops.push(Op::Push(ScriptValue::Text(s))),
            Some(Tok::True) => ops.push(Op::Push(ScriptValue::Bool(true))),
            Some(Tok::False) => ops.push(Op::Push(ScriptValue::Bool(false))),
            Some(Tok::LParen) => {
                self.parse_expr(ops)?;
                self.expect(&Tok::RParen)?;
            }
            Some(Tok::LBracket) => {
                let mut cnt = 0usize;
                if self.peek() != Some(&Tok::RBracket) {
                    loop {
                        self.parse_expr(ops)?;
                        cnt += 1;
                        if self.peek() == Some(&Tok::Comma) {
                            self.next();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&Tok::RBracket)?;
                ops.push(Op::MakeArray(cnt));
            }
            Some(Tok::Ident(name)) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.next();
                    let mut argc = 0usize;
                    if self.peek() != Some(&Tok::RParen) {
                        loop {
                            self.parse_expr(ops)?;
                            argc += 1;
                            if self.peek() == Some(&Tok::Comma) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    ops.push(Op::CallFn { name, argc });
                } else if let Some(slot) = self.locals.as_ref().and_then(|m| m.get(&name).copied()) {
                    ops.push(Op::LoadLocal(slot));
                } else {
                    ops.push(Op::Load(name));
                }
            }
            other => return Err(ScriptError::CompileError(format!("expressao inesperada: {other:?}"))),
        }
        Ok(())
    }
}

/// Compila a linguagem completa de scripting (`fn`, recursão, expressões, `if`/`else`, `while`, arrays).
pub fn compile_script(source: &str) -> Result<ScriptProgram, ScriptError> {
    let toks = lex(source)?;
    let mut c = Compiler { toks, pos: 0, locals: None };
    c.compile_program()
}

// ---------- Mini-script retrocompatível ----------

pub fn compile_mini_script(source: &str) -> Result<Vec<Op>, ScriptError> {
    let mut ops = Vec::new();
    let mut if_stack: Vec<(usize, Option<usize>)> = Vec::new();
    let mut while_stack: Vec<(usize, usize)> = Vec::new();

    for raw in source.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        match tokens[0] {
            "set" if tokens.len() == 4 && tokens[2] == "=" => {
                emit_atom(tokens[3], &mut ops);
                ops.push(Op::Store(tokens[1].to_string()));
            }
            "set" if tokens.len() == 6 && tokens[2] == "=" => {
                emit_expr(tokens[3], tokens[4], tokens[5], &mut ops)?;
                ops.push(Op::Store(tokens[1].to_string()));
            }
            "if" if tokens.len() == 4 => {
                emit_expr(tokens[1], tokens[2], tokens[3], &mut ops)?;
                let jmp_idx = ops.len();
                ops.push(Op::JumpIfFalse(0));
                if_stack.push((jmp_idx, None));
            }
            "else" if tokens.len() == 1 => {
                let (if_jmp, else_slot) = if_stack
                    .last_mut()
                    .ok_or_else(|| ScriptError::CompileError("else sem if".into()))?;
                let end_jmp = ops.len();
                ops.push(Op::Jump(0));
                let else_start = ops.len();
                ops[*if_jmp] = Op::JumpIfFalse(else_start);
                *else_slot = Some(end_jmp);
            }
            "endif" if tokens.len() == 1 => {
                let (if_jmp, else_slot) = if_stack
                    .pop()
                    .ok_or_else(|| ScriptError::CompileError("endif sem if".into()))?;
                let target = ops.len();
                if let Some(ej) = else_slot {
                    ops[ej] = Op::Jump(target);
                } else {
                    ops[if_jmp] = Op::JumpIfFalse(target);
                }
            }
            "while" if tokens.len() == 4 => {
                let cond_start = ops.len();
                emit_expr(tokens[1], tokens[2], tokens[3], &mut ops)?;
                let exit_jmp = ops.len();
                ops.push(Op::JumpIfFalse(0));
                while_stack.push((cond_start, exit_jmp));
            }
            "endwhile" if tokens.len() == 1 => {
                let (cond_start, exit_jmp) = while_stack
                    .pop()
                    .ok_or_else(|| ScriptError::CompileError("endwhile sem while".into()))?;
                ops.push(Op::Jump(cond_start));
                let after = ops.len();
                ops[exit_jmp] = Op::JumpIfFalse(after);
            }
            "call" if tokens.len() >= 2 => {
                for arg in &tokens[2..] {
                    emit_atom(arg, &mut ops);
                }
                ops.push(Op::CallHost {
                    name: tokens[1].to_string(),
                    argc: tokens.len() - 2,
                });
            }
            "return" if tokens.len() == 2 => {
                emit_atom(tokens[1], &mut ops);
                ops.push(Op::Halt);
            }
            other => return Err(ScriptError::CompileError(other.to_string())),
        }
    }
    if !if_stack.is_empty() || !while_stack.is_empty() {
        return Err(ScriptError::CompileError("bloco if/while nao fechado".into()));
    }
    Ok(ops)
}

fn emit_expr(lhs: &str, op: &str, rhs: &str, ops: &mut Vec<Op>) -> Result<(), ScriptError> {
    emit_atom(lhs, ops);
    emit_atom(rhs, ops);
    match op {
        "+" => ops.push(Op::Add),
        "-" => ops.push(Op::Sub),
        "*" => ops.push(Op::Mul),
        "/" => ops.push(Op::Div),
        "<" => ops.push(Op::Lt),
        ">" => ops.push(Op::Gt),
        "==" => ops.push(Op::Eq),
        "!=" => ops.push(Op::Neq),
        "<=" => { ops.push(Op::Gt); ops.push(Op::Not); }
        ">=" => { ops.push(Op::Lt); ops.push(Op::Not); }
        other => return Err(ScriptError::CompileError(other.to_string())),
    }
    Ok(())
}

fn emit_atom(tok: &str, ops: &mut Vec<Op>) {
    if let Ok(n) = tok.parse::<f64>() {
        ops.push(Op::Push(ScriptValue::Num(n)));
    } else if tok == "true" {
        ops.push(Op::Push(ScriptValue::Bool(true)));
    } else if tok == "false" {
        ops.push(Op::Push(ScriptValue::Bool(false)));
    } else {
        ops.push(Op::Load(tok.to_string()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_compiles_calls_host_and_enforces_fuel() {
        let code = compile_mini_script("set dmg = base * 2\ncall bonus dmg\nreturn dmg").unwrap();
        let mut vm = ScriptVm::new();
        vm.set_global("base", ScriptValue::Num(15.0));
        vm.register_host("bonus", |args| Ok(ScriptValue::Num(args[0].as_num()? + 5.0)));
        assert_eq!(vm.run(&code, 100), Ok(ScriptValue::Num(30.0)));
        assert_eq!(vm.run(&[Op::Jump(0)], 50), Err(ScriptError::OutOfFuel));
    }

    #[test]
    fn full_language_supports_recursion_arrays_and_precedence() {
        let src = r#"
            fn fib(n) {
                if n <= 1 { return n; }
                return fib(n - 1) + fib(n - 2);
            }
            let arr = [2, 3, 5];
            let x = (arr[0] + arr[1]) * arr[2] + len(arr);
            return fib(7) + x;
        "#;
        let prog = compile_script(src).unwrap();
        let mut vm = ScriptVm::new();
        // fib(7)=13, x=(2+3)*5 + 3 = 28 -> 41
        assert_eq!(vm.eval_program(&prog, 5000), Ok(ScriptValue::Num(41.0)));
    }
}
