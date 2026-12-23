use std::path::PathBuf;

/// The per-install bearer token the Python API requires (`~/.config/keel/api_token`, created by the server).
#[tauri::command]
fn api_token() -> Result<String, String> {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .ok_or("no home directory")?;
    let path = PathBuf::from(home).join(".config").join("keel").join("api_token");
    std::fs::read_to_string(&path)
        .map(|t| t.trim().to_string())
        .map_err(|e| format!("cannot read {}: {e}", path.display()))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![api_token])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
