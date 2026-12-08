use oxidia_engine::{Entity, SparseSet, World};
#[derive(Clone, Debug, PartialEq)]
struct Pos(f32, f32);
#[derive(Clone, Debug, PartialEq)]
struct Health(i32);

#[test]
fn sparse_set_insert_get_remove() {
    let mut set = SparseSet::<Pos>::new();
    let e0 = Entity::new(0, 0);
    let e1 = Entity::new(1, 0);
    assert!(set.insert(e0, Pos(1.0, 2.0)).is_none());
    assert!(set.insert(e1, Pos(3.0, 4.0)).is_none());
    assert_eq!(set.len(), 2);
    assert_eq!(set.get(e0), Some(&Pos(1.0, 2.0)));
    assert_eq!(set.remove(e0), Some(Pos(1.0, 2.0)));
    assert!(!set.contains(e0));
    assert_eq!(set.get(e1), Some(&Pos(3.0, 4.0)));
}

#[test]
fn sparse_set_overwrite_returns_old() {
    let mut set = SparseSet::new();
    let e = Entity::new(5, 0);
    set.insert(e, 10i32);
    assert_eq!(set.insert(e, 20), Some(10));
}

#[test]
fn world_spawn_despawn_generation() {
    let mut w = World::new();
    let a = w.spawn();
    w.insert(a, Health(100));
    assert!(w.despawn(a));
    assert!(!w.is_alive(a));
    let b = w.spawn();
    assert_eq!(b.index(), a.index());
    assert_ne!(b.generation(), a.generation());
}

#[test]
fn world_query_and_join() {
    let mut w = World::new();
    let a = w.spawn();
    let b = w.spawn();
    let c = w.spawn();
    w.insert(a, Pos(0.0, 0.0));
    w.insert(a, Health(10));
    w.insert(b, Pos(1.0, 1.0));
    w.insert(c, Health(99));
    let join = w.query2_cloned::<Pos, Health>();
    assert_eq!(join.len(), 1);
    assert_eq!(join[0].0, a);
}

#[test]
fn world_for_each_mut() {
    let mut w = World::new();
    for i in 0..5 {
        let e = w.spawn();
        w.insert(e, Health(i));
    }
    w.for_each_mut::<Health>(|_e, h| h.0 *= 2);
    let mut vals: Vec<_> = w.query::<Health>().into_iter().map(|(_, h)| h.0).collect();
    vals.sort();
    assert_eq!(vals, vec![0, 2, 4, 6, 8]);
}

#[test]
fn despawn_clears_all_components() {
    let mut w = World::new();
    let e = w.spawn();
    w.insert(e, Pos(9.0, 9.0));
    w.insert(e, Health(1));
    w.despawn(e);
    assert_eq!(w.component_count::<Pos>(), 0);
    assert_eq!(w.component_count::<Health>(), 0);
}
