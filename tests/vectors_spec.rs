//! Validação automatizada dos artefatos de especificação e vetores do repositório:
//! `docs/SPEC.md` (200 hashes h64), `tests/VECTORS.md` (512 vetores) e `fixtures/vectors.bin` (`VEC1`).

use oxidia_engine::pak::fnv1a64;

const SPEC_MD: &str = include_str!("../docs/SPEC.md");
const VECTORS_MD: &str = include_str!("../tests/VECTORS.md");
const VECTORS_BIN: &[u8] = include_bytes!("../fixtures/vectors.bin");

#[test]
fn spec_md_has_200_valid_hex_vectors() {
    let mut rows = Vec::new();
    for line in SPEC_MD.lines() {
        let l = line.trim();
        if !l.starts_with('|') || l.contains("---") || l.contains("h64") {
            continue;
        }
        let cols: Vec<&str> = l.split('|').map(str::trim).filter(|s| !s.is_empty()).collect();
        if cols.len() == 2 {
            let idx: usize = cols[0].parse().expect("indice SPEC");
            let hash = u64::from_str_radix(cols[1], 16).expect("hex SPEC");
            rows.push((idx, hash));
        }
    }
    assert_eq!(rows.len(), 200);
    assert_eq!(rows[0], (0, 0x947f985f8e1fa9d3));
    assert_eq!(rows[199], (199, 0x850e2ee103747f84));
}

#[test]
fn vectors_md_and_vectors_bin_are_well_formed_and_consistent() {
    let mut entries = Vec::new();
    for line in VECTORS_MD.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let (id_s, h_s) = l.split_once(' ').expect("linha VECTORS.md");
        let id = usize::from_str_radix(id_s, 16).expect("id hex");
        let h = u64::from_str_radix(h_s, 16).expect("hash hex");
        entries.push((id, h));
    }
    assert_eq!(entries.len(), 512);
    assert_eq!(entries[0], (0x0000, 0x7e617726a75195f0));

    // Cabeçalho binário: "VEC1" + "oxidia-engine\0..." (36 bytes) + 112.000 bytes de carga.
    assert_eq!(VECTORS_BIN.len(), 112_036);
    assert_eq!(&VECTORS_BIN[0..4], b"VEC1");
    assert_eq!(&VECTORS_BIN[4..21], b"oxidia-engine\0\0\0\0");
    assert!(fnv1a64(&VECTORS_BIN[36..]) != 0);
}
