//! Whether a library comes from its maker: Windows' own check of its signature, and the signer's name. Nothing is fetched from the network.
//! `TLG_UPSCALER_UNSIGNED=1` leaves it out (makers' development builds).

use std::ffi::c_void;
use std::path::Path;

/// An error unless `path` carries a valid signature whose signer's name begins with `publisher`.
pub fn by(path: &Path, publisher: &str) -> Result<(), String> {
    use windows_sys::Win32::Security::Cryptography::{CERT_NAME_SIMPLE_DISPLAY_TYPE, CertGetNameStringW};
    use windows_sys::Win32::Security::WinTrust::*;
    if std::env::var("TLG_UPSCALER_UNSIGNED").is_ok_and(|v| v == "1") {
        return Ok(());
    }
    let wide = crate::wide(path.as_os_str());
    // SAFETY: plain structures for WinVerifyTrust, alive until its state is
    // closed; the signer's certificate is read before that.
    unsafe {
        let mut file: WINTRUST_FILE_INFO = std::mem::zeroed();
        file.cbStruct = std::mem::size_of::<WINTRUST_FILE_INFO>() as u32;
        file.pcwszFilePath = wide.as_ptr();
        let mut data: WINTRUST_DATA = std::mem::zeroed();
        data.cbStruct = std::mem::size_of::<WINTRUST_DATA>() as u32;
        data.dwUIChoice = WTD_UI_NONE;
        data.fdwRevocationChecks = WTD_REVOKE_NONE;
        data.dwUnionChoice = WTD_CHOICE_FILE;
        data.Anonymous.pFile = &mut file;
        data.dwStateAction = WTD_STATEACTION_VERIFY;
        data.dwProvFlags = WTD_CACHE_ONLY_URL_RETRIEVAL;
        let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
        let r = WinVerifyTrust(std::ptr::null_mut(), &mut action, &mut data as *mut WINTRUST_DATA as *mut c_void);
        // (The signer: the first certificate of the first signer's chain.)
        let mut signer = String::new();
        if r == 0 {
            let prov = WTHelperProvDataFromStateData(data.hWVTStateData);
            let sgnr = if prov.is_null() { std::ptr::null_mut() } else { WTHelperGetProvSignerFromChain(prov, 0, 0, 0) };
            if !sgnr.is_null() && (*sgnr).csCertChain > 0 && !(*sgnr).pasCertChain.is_null() {
                let cert = (*(*sgnr).pasCertChain).pCert;
                if !cert.is_null() {
                    let mut buf = [0u16; 256];
                    let n = CertGetNameStringW(cert, CERT_NAME_SIMPLE_DISPLAY_TYPE, 0, std::ptr::null(), buf.as_mut_ptr(), buf.len() as u32);
                    if n > 1 {
                        signer = String::from_utf16_lossy(&buf[..n as usize - 1]);
                    }
                }
            }
        }
        data.dwStateAction = WTD_STATEACTION_CLOSE;
        WinVerifyTrust(std::ptr::null_mut(), &mut action, &mut data as *mut WINTRUST_DATA as *mut c_void);
        if r != 0 {
            return Err(format!("{} has no valid signature (WinVerifyTrust {:#x})", path.display(), r as u32));
        }
        if !signer.starts_with(publisher) {
            return Err(format!("{} is signed by {signer:?}, not {publisher}", path.display()));
        }
        Ok(())
    }
}
