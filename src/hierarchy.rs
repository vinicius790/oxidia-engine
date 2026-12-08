//! Hierarquia ECS (v1): Parent/Children + transform global com guarda contra ciclos.
use crate::ecs::{Entity, World};
use crate::math::Vec2;
use crate::scene::Transform2D;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parent(pub Entity);
#[derive(Clone, Debug, Default)]
pub struct Children(pub Vec<Entity>);

const MAX_DEPTH: usize = 64;

/// Liga `child` a `parent`. Falha se for ciclo ou entidade morta.
pub fn set_parent(world: &mut World, child: Entity, parent: Entity) -> bool {
    if child == parent || !world.is_alive(child) || !world.is_alive(parent) {
        return false;
    }
    // ciclo: `parent` não pode descender de `child`
    let mut cur = parent;
    for _ in 0..MAX_DEPTH {
        match world.get::<Parent>(cur) {
            Some(Parent(p)) if *p == child => return false,
            Some(Parent(p)) => cur = *p,
            None => break,
        }
    }
    if let Some(Parent(old)) = world.get::<Parent>(child).copied() {
        if let Some(c) = world.get_mut::<Children>(old) {
            c.0.retain(|e| *e != child);
        }
    }
    world.insert(child, Parent(parent));
    if world.get::<Children>(parent).is_none() {
        world.insert(parent, Children::default());
    }
    world.get_mut::<Children>(parent).unwrap().0.push(child);
    true
}

fn compose(p: &Transform2D, c: &Transform2D) -> Transform2D {
    let (s, co) = p.rotation.sin_cos();
    let scaled = Vec2::new(c.position.x * p.scale.x, c.position.y * p.scale.y);
    Transform2D {
        position: p.position + Vec2::new(scaled.x * co - scaled.y * s, scaled.x * s + scaled.y * co),
        rotation: p.rotation + c.rotation,
        scale: Vec2::new(p.scale.x * c.scale.x, p.scale.y * c.scale.y),
    }
}

/// Transform no espaço do mundo, subindo a cadeia de pais.
pub fn global_transform(world: &World, e: Entity) -> Option<Transform2D> {
    let mut t = *world.get::<Transform2D>(e)?;
    let mut cur = e;
    for _ in 0..MAX_DEPTH {
        let Some(Parent(p)) = world.get::<Parent>(cur) else { break };
        let pt = world.get::<Transform2D>(*p)?;
        t = compose(pt, &t);
        cur = *p;
    }
    Some(t)
}

/// Despawn recursivo: remove a entidade e todos os descendentes.
pub fn despawn_recursive(world: &mut World, e: Entity) {
    let kids = world.get::<Children>(e).map(|c| c.0.clone()).unwrap_or_default();
    for k in kids {
        despawn_recursive(world, k);
    }
    if let Some(Parent(p)) = world.get::<Parent>(e).copied() {
        if let Some(c) = world.get_mut::<Children>(p) {
            c.0.retain(|x| *x != e);
        }
    }
    world.despawn(e);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tf(x: f32, y: f32) -> Transform2D {
        Transform2D { position: Vec2::new(x, y), ..Default::default() }
    }
    #[test]
    fn child_follows_parent_and_rejects_cycles() {
        let mut w = World::new();
        let (a, b) = (w.spawn(), w.spawn());
        w.insert(a, tf(10.0, 0.0));
        w.insert(b, tf(1.0, 2.0));
        assert!(set_parent(&mut w, b, a));
        assert!(!set_parent(&mut w, a, b));
        let g = global_transform(&w, b).unwrap();
        assert!((g.position.x - 11.0).abs() < 1e-5 && (g.position.y - 2.0).abs() < 1e-5);
    }
    #[test]
    fn recursive_despawn() {
        let mut w = World::new();
        let (a, b) = (w.spawn(), w.spawn());
        set_parent(&mut w, b, a);
        despawn_recursive(&mut w, a);
        assert_eq!(w.alive_count(), 0);
    }
}
