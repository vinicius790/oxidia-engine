//! Math 3D (v1.0): Vec3 ops, Quat, Transform3D, Ray, Plane, Aabb3, Mat4 perspective/look_at.
use crate::math::{Mat4, Vec3};
use std::ops::{Mul, Neg, Sub};

impl Vec3 {
    pub const ONE: Self = Self { x: 1.0, y: 1.0, z: 1.0 };
    pub const X: Self = Self { x: 1.0, y: 0.0, z: 0.0 };
    pub const Y: Self = Self { x: 0.0, y: 1.0, z: 0.0 };
    pub const Z: Self = Self { x: 0.0, y: 0.0, z: 1.0 };
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }
    pub fn normalized(self) -> Self {
        let l = self.length();
        if l > 1e-8 {
            self * (1.0 / l)
        } else {
            Self::ZERO
        }
    }
    pub fn lerp(self, o: Self, t: f32) -> Self {
        self + (o - self) * t
    }
    pub fn distance(self, o: Self) -> f32 {
        (self - o).length()
    }
    pub fn reflect(self, normal: Self) -> Self {
        self - normal * (2.0 * self.dot(normal))
    }
    pub fn min(self, o: Self) -> Self {
        Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }
    pub fn max(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }
}
impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        Self::new(self.x - r.x, self.y - r.y, self.z - r.z)
    }
}
impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Mat4 {
    pub fn perspective(fovy: f32, aspect: f32, near: f32, far: f32) -> Self {
        let f = 1.0 / (fovy * 0.5).tan();
        let mut m = [0.0f32; 16];
        m[0] = f / aspect;
        m[5] = f;
        m[10] = (far + near) / (near - far);
        m[11] = -1.0;
        m[14] = 2.0 * far * near / (near - far);
        Self { m }
    }
    pub fn look_at(eye: Vec3, center: Vec3, up: Vec3) -> Self {
        let f = (center - eye).normalized();
        let s = f.cross(up).normalized();
        let u = s.cross(f);
        let mut m = Self::IDENTITY;
        m.m[0] = s.x;
        m.m[4] = s.y;
        m.m[8] = s.z;
        m.m[1] = u.x;
        m.m[5] = u.y;
        m.m[9] = u.z;
        m.m[2] = -f.x;
        m.m[6] = -f.y;
        m.m[10] = -f.z;
        m.m[12] = -s.dot(eye);
        m.m[13] = -u.dot(eye);
        m.m[14] = f.dot(eye);
        m
    }
    pub fn scale(s: Vec3) -> Self {
        let mut m = Self::IDENTITY;
        m.m[0] = s.x;
        m.m[5] = s.y;
        m.m[10] = s.z;
        m
    }
    pub fn rotation_x(rad: f32) -> Self {
        let (s, c) = rad.sin_cos();
        let mut m = Self::IDENTITY;
        m.m[5] = c;
        m.m[6] = s;
        m.m[9] = -s;
        m.m[10] = c;
        m
    }
    pub fn rotation_y(rad: f32) -> Self {
        let (s, c) = rad.sin_cos();
        let mut m = Self::IDENTITY;
        m.m[0] = c;
        m.m[2] = -s;
        m.m[8] = s;
        m.m[10] = c;
        m
    }
    pub fn rotation_z(rad: f32) -> Self {
        let (s, c) = rad.sin_cos();
        let mut m = Self::IDENTITY;
        m.m[0] = c;
        m.m[1] = s;
        m.m[4] = -s;
        m.m[5] = c;
        m
    }
    pub fn transpose(self) -> Self {
        let mut out = [0.0f32; 16];
        for r in 0..4 {
            for c in 0..4 {
                out[c * 4 + r] = self.m[r * 4 + c];
            }
        }
        Self { m: out }
    }
    /// Inversa geral 4x4 por eliminação de Gauss-Jordan; retorna `None` se singular.
    pub fn inverse(self) -> Option<Self> {
        let mut a = [[0.0f64; 8]; 4];
        for r in 0..4 {
            for c in 0..4 {
                a[r][c] = self.m[c * 4 + r] as f64;
                a[r][4 + c] = if r == c { 1.0 } else { 0.0 };
            }
        }
        for col in 0..4 {
            let mut piv = col;
            for r in (col + 1)..4 {
                if a[r][col].abs() > a[piv][col].abs() {
                    piv = r;
                }
            }
            if a[piv][col].abs() < 1e-12 {
                return None;
            }
            a.swap(col, piv);
            let div = a[col][col];
            for j in 0..8 {
                a[col][j] /= div;
            }
            for r in 0..4 {
                if r != col {
                    let f = a[r][col];
                    for j in 0..8 {
                        a[r][j] -= f * a[col][j];
                    }
                }
            }
        }
        let mut out = [0.0f32; 16];
        for r in 0..4 {
            for c in 0..4 {
                out[c * 4 + r] = a[r][4 + c] as f32;
            }
        }
        Some(Self { m: out })
    }
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        let v = self.transform_vec4(crate::math::Vec4::new(p.x, p.y, p.z, 1.0));
        if v.w.abs() > 1e-8 {
            Vec3::new(v.x / v.w, v.y / v.w, v.z / v.w)
        } else {
            v.xyz()
        }
    }
    pub fn transform_dir(self, d: Vec3) -> Vec3 {
        self.transform_vec4(crate::math::Vec4::new(d.x, d.y, d.z, 0.0)).xyz()
    }
}

/// Matriz 3x3 (column-major) para normais e tensores de inércia.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3 {
    pub m: [f32; 9],
}
impl Mat3 {
    pub const IDENTITY: Self = Self { m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] };
    pub fn from_mat4(mat: Mat4) -> Self {
        Self {
            m: [
                mat.m[0], mat.m[1], mat.m[2],
                mat.m[4], mat.m[5], mat.m[6],
                mat.m[8], mat.m[9], mat.m[10],
            ],
        }
    }
    pub fn mul_vec3(self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0] * v.x + self.m[3] * v.y + self.m[6] * v.z,
            self.m[1] * v.x + self.m[4] * v.y + self.m[7] * v.z,
            self.m[2] * v.x + self.m[5] * v.y + self.m[8] * v.z,
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Sphere {
    pub center: Vec3,
    pub radius: f32,
}
impl Sphere {
    pub fn new(center: Vec3, radius: f32) -> Self {
        Self { center, radius }
    }
    pub fn intersects_sphere(&self, o: &Self) -> bool {
        let sum = self.radius + o.radius;
        (self.center - o.center).length() <= sum
    }
    pub fn hit_ray(&self, ray: &Ray) -> Option<f32> {
        let oc = ray.origin - self.center;
        let a = ray.dir.dot(ray.dir);
        let b = 2.0 * oc.dot(ray.dir);
        let c = oc.dot(oc) - self.radius * self.radius;
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 {
            return None;
        }
        let sq = disc.sqrt();
        let t0 = (-b - sq) / (2.0 * a);
        if t0 >= 0.0 {
            Some(t0)
        } else {
            let t1 = (-b + sq) / (2.0 * a);
            (t1 >= 0.0).then_some(t1)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}
impl Quat {
    pub const IDENTITY: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };
    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
        let a = axis.normalized();
        let (s, c) = (angle * 0.5).sin_cos();
        Self { x: a.x * s, y: a.y * s, z: a.z * s, w: c }
    }
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z + self.w * o.w
    }
    pub fn normalized(self) -> Self {
        let l = self.dot(self).sqrt();
        if l < 1e-8 {
            return Self::IDENTITY;
        }
        Self { x: self.x / l, y: self.y / l, z: self.z / l, w: self.w / l }
    }
    pub fn conjugate(self) -> Self {
        Self { x: -self.x, y: -self.y, z: -self.z, w: self.w }
    }
    pub fn rotate(self, v: Vec3) -> Vec3 {
        let q = Vec3::new(self.x, self.y, self.z);
        let t = q.cross(v) * 2.0;
        v + t * self.w + q.cross(t)
    }
    pub fn slerp(self, mut o: Self, t: f32) -> Self {
        let mut d = self.dot(o);
        if d < 0.0 {
            o = Self { x: -o.x, y: -o.y, z: -o.z, w: -o.w };
            d = -d;
        }
        if d > 0.9995 {
            return Self {
                x: self.x + (o.x - self.x) * t,
                y: self.y + (o.y - self.y) * t,
                z: self.z + (o.z - self.z) * t,
                w: self.w + (o.w - self.w) * t,
            }
            .normalized();
        }
        let th = d.clamp(-1.0, 1.0).acos();
        let (a, b) = (((1.0 - t) * th).sin() / th.sin(), (t * th).sin() / th.sin());
        Self {
            x: self.x * a + o.x * b,
            y: self.y * a + o.y * b,
            z: self.z * a + o.z * b,
            w: self.w * a + o.w * b,
        }
    }
    pub fn to_mat4(self) -> Mat4 {
        let Self { x, y, z, w } = self.normalized();
        let mut m = Mat4::IDENTITY;
        m.m[0] = 1.0 - 2.0 * (y * y + z * z);
        m.m[1] = 2.0 * (x * y + z * w);
        m.m[2] = 2.0 * (x * z - y * w);
        m.m[4] = 2.0 * (x * y - z * w);
        m.m[5] = 1.0 - 2.0 * (x * x + z * z);
        m.m[6] = 2.0 * (y * z + x * w);
        m.m[8] = 2.0 * (x * z + y * w);
        m.m[9] = 2.0 * (y * z - x * w);
        m.m[10] = 1.0 - 2.0 * (x * x + y * y);
        m
    }
}
impl Mul for Quat {
    type Output = Self;
    fn mul(self, r: Self) -> Self {
        Self {
            x: self.w * r.x + self.x * r.w + self.y * r.z - self.z * r.y,
            y: self.w * r.y - self.x * r.z + self.y * r.w + self.z * r.x,
            z: self.w * r.z + self.x * r.y - self.y * r.x + self.z * r.w,
            w: self.w * r.w - self.x * r.x - self.y * r.y - self.z * r.z,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Transform3D {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}
impl Default for Transform3D {
    fn default() -> Self {
        Self { position: Vec3::ZERO, rotation: Quat::IDENTITY, scale: Vec3::ONE }
    }
}
impl Transform3D {
    pub fn matrix(&self) -> Mat4 {
        Mat4::translation(self.position)
            .mul(self.rotation.to_mat4())
            .mul(Mat4::scale(self.scale))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Aabb3 {
    pub min: Vec3,
    pub max: Vec3,
}
impl Aabb3 {
    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }
    pub fn intersects(&self, o: &Self) -> bool {
        self.min.x <= o.max.x && self.max.x >= o.min.x
            && self.min.y <= o.max.y && self.max.y >= o.min.y
            && self.min.z <= o.max.z && self.max.z >= o.min.z
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}
impl Ray {
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }
    /// Slab test; retorna distância t de entrada (>=0) se houver interseção.
    pub fn hit_aabb(&self, b: &Aabb3) -> Option<f32> {
        let (mut tmin, mut tmax) = (0.0f32, f32::INFINITY);
        for (o, d, lo, hi) in [
            (self.origin.x, self.dir.x, b.min.x, b.max.x),
            (self.origin.y, self.dir.y, b.min.y, b.max.y),
            (self.origin.z, self.dir.z, b.min.z, b.max.z),
        ] {
            if d.abs() < 1e-12 {
                if o < lo || o > hi {
                    return None;
                }
            } else {
                let (mut t0, mut t1) = ((lo - o) / d, (hi - o) / d);
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                }
                tmin = tmin.max(t0);
                tmax = tmax.min(t1);
                if tmin > tmax {
                    return None;
                }
            }
        }
        Some(tmin)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Plane {
    pub normal: Vec3,
    pub d: f32,
}
impl Plane {
    pub fn distance(&self, p: Vec3) -> f32 {
        self.normal.dot(p) + self.d
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quat_rotates_x_to_y() {
        let q = Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2);
        let v = q.rotate(Vec3::X);
        assert!((v.x).abs() < 1e-5 && (v.y - 1.0).abs() < 1e-5);
    }
    #[test]
    fn ray_hits_box() {
        let b = Aabb3::new(Vec3::new(-1.0, -1.0, -1.0), Vec3::ONE);
        let r = Ray { origin: Vec3::new(0.0, 0.0, -5.0), dir: Vec3::Z };
        assert!((r.hit_aabb(&b).unwrap() - 4.0).abs() < 1e-5);
        let miss = Ray { origin: Vec3::new(5.0, 0.0, -5.0), dir: Vec3::Z };
        assert!(miss.hit_aabb(&b).is_none());
    }
    #[test]
    fn slerp_endpoints() {
        let a = Quat::IDENTITY;
        let b = Quat::from_axis_angle(Vec3::Y, 1.0);
        assert!(a.slerp(b, 1.0).dot(b) > 0.9999);
    }
    #[test]
    fn mat4_inverse_and_sphere_ray() {
        let m = Mat4::translation(Vec3::new(3.0, -2.0, 5.0)).mul(Mat4::rotation_y(0.7));
        let inv = m.inverse().unwrap();
        let id = m.mul(inv);
        for i in 0..16 {
            let exp = Mat4::IDENTITY.m[i];
            assert!((id.m[i] - exp).abs() < 1e-4, "idx {i}: {}", id.m[i]);
        }
        let s = Sphere::new(Vec3::new(0.0, 0.0, 5.0), 1.0);
        let t = s.hit_ray(&Ray { origin: Vec3::ZERO, dir: Vec3::Z }).unwrap();
        assert!((t - 4.0).abs() < 1e-4);
    }
}
