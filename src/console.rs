#[cfg(windows)]
pub fn attach() {
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::Console::{
        AttachConsole, GetStdHandle, SetStdHandle, ATTACH_PARENT_PROCESS, STD_ERROR_HANDLE,
        STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
    };
    unsafe {
        if AttachConsole(ATTACH_PARENT_PROCESS) == 0 {
            return;
        }
        for std_handle in [STD_OUTPUT_HANDLE, STD_ERROR_HANDLE, STD_INPUT_HANDLE] {
            let name = if std_handle == STD_INPUT_HANDLE {
                "CONIN$"
            } else {
                "CONOUT$"
            };
            if let Ok(file) = File::options().read(true).write(true).open(name) {
                let handle = file.as_raw_handle();
                let _ = GetStdHandle(std_handle);
                let _ = SetStdHandle(std_handle, handle);
                std::mem::forget(file);
            }
        }
    }
}

#[cfg(not(windows))]
pub fn attach() {}
