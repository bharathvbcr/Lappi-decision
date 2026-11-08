//! The one hex helper the ft row, the export manifest and the sidecar reader use is
//! `ojas_io::sha256::to_hex` (ojas's `run_control::hex` is crate-private, so Lappi cannot call it).
//! Pinned against the FIPS 180-4 test vector for "abc" and the empty message, so a change of
//! helper cannot move a recorded digest unseen.

use ojas_io::sha256::{sha256, to_hex};

#[test]
fn the_digest_hex_is_lowercase_padded_and_the_published_vectors() {
    assert_eq!(
        to_hex(&sha256(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        to_hex(&sha256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(to_hex(&[0x00, 0x0f, 0xf0, 0xff]), "000ff0ff");
}
