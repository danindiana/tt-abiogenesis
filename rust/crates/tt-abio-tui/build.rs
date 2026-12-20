use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let root_dir = manifest_dir.join("../../..").canonicalize().unwrap();
    let lib_dir = root_dir.join("lib");
    let lib_name = env::var("TT_ABIO_CAPI_LIB").unwrap_or_else(|_| "tt_abio_capi".to_string());

    println!("cargo:rerun-if-env-changed=TT_ABIO_CAPI_LIB");
    println!("cargo:rerun-if-changed={}", lib_dir.join(format!("lib{}.so", lib_name)).display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib={}", lib_name);
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib");
}
