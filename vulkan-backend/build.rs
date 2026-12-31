use std::{env, fs, path::PathBuf};
fn main() {
    for name in ["matmul", "matmul_tiled"] {
        compile(name);
    }
}
fn compile(name: &str) {
    println!("cargo:rerun-if-changed=src/{name}.wgsl");
    let src = fs::read_to_string(format!("src/{name}.wgsl")).unwrap();
    let m = naga::front::wgsl::parse_str(&src).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&m)
    .unwrap();
    let opts = naga::back::spv::Options {
        lang_version: (1, 0),
        ..Default::default()
    };
    let pipeline = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: "main".into(),
    };
    let words = naga::back::spv::write_vec(&m, &info, &opts, Some(&pipeline)).unwrap();
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    fs::write(
        PathBuf::from(env::var("OUT_DIR").unwrap()).join(format!("{name}.spv")),
        bytes,
    )
    .unwrap();
}
