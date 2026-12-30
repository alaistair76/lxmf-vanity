fn main() {
    if std::env::var_os("CARGO_FEATURE_HIP").is_none() {
        return;
    }
    let out = std::env::var("OUT_DIR").unwrap();
    let hipcc = std::env::var("HIPCC").unwrap_or_else(|_| "/opt/rocm/bin/hipcc".into());
    let status = std::process::Command::new(hipcc)
        .args(["-O3", "-std=c++17", "-fPIC", "-c", "src/gpu/hip.cpp", "-o"])
        .arg(format!("{out}/hip.o"))
        .status()
        .expect("hipcc is required for --features hip");
    assert!(status.success(), "HIP kernel compilation failed");
    let status = std::process::Command::new("ar")
        .args([
            "crus",
            &format!("{out}/liblxmf_hip.a"),
            &format!("{out}/hip.o"),
        ])
        .status()
        .expect("ar is required");
    assert!(status.success(), "HIP library archive failed");
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-search=native=/opt/rocm/lib");
    println!("cargo:rustc-link-lib=static=lxmf_hip");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rerun-if-changed=src/gpu/hip.cpp");
    println!("cargo:rerun-if-changed=src/gpu/common.h");
}
