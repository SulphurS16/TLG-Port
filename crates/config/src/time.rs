//! The time as the port names files by it: UTC, one text that sorts by it; and the same for the player, by the PC's own clock.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// `YYYYMMDD-HHMMSS` now.
pub fn stamp() -> String {
    stamp_of(SystemTime::now())
}

pub fn stamp_of(t: SystemTime) -> String {
    let t = t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (days, s) = ((t / 86400) as i64, t % 86400);
    // The day in the calendar from the days since 1970 (Howard Hinnant's civil_from_days).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (m <= 2) as i64;
    format!("{y:04}{m:02}{d:02}-{:02}{:02}{:02}", s / 3600, s / 60 % 60, s % 60)
}

/// The moment a stamp names.
fn moment(stamp: &str) -> Option<SystemTime> {
    let n = |r: std::ops::Range<usize>| stamp.get(r)?.parse::<i64>().ok();
    let (y, m, d, h, min, s) = (n(0..4)?, n(4..6)?, n(6..8)?, n(9..11)?, n(11..13)?, n(13..15)?);
    // (The same calendar the other way: days_from_civil.)
    let y = y - (m <= 2) as i64;
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let days = era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468;
    u64::try_from(days * 86400 + h * 3600 + min * 60 + s).ok().map(|t| UNIX_EPOCH + Duration::from_secs(t))
}

/// A stamp for the player, by the PC's clock and time zone: 2026-12-22 01:05. (By UTC where the system can't be asked.)
pub fn said(stamp: &str) -> String {
    let Some(t) = moment(stamp) else { return stamp.to_string() };
    let (ahead, behind) = away(t).unwrap_or_default();
    let s = stamp_of(t + ahead - behind);
    format!("{}-{}-{} {}:{}", &s[..4], &s[4..6], &s[6..8], &s[9..11], &s[11..13])
}

/// How far the PC's own time is ahead of UTC at a moment, or behind it (the other one is nothing).
#[cfg(windows)]
fn away(t: SystemTime) -> Option<(Duration, Duration)> {
    use windows_sys::Win32::Foundation::{FILETIME, SYSTEMTIME};
    use windows_sys::Win32::System::Time::{FileTimeToSystemTime, SystemTimeToFileTime, SystemTimeToTzSpecificLocalTime};
    // (Windows counts tenths of a microsecond from 1601 on.)
    let n = (t.duration_since(UNIX_EPOCH).ok()?.as_secs() + 11_644_473_600) * 10_000_000;
    let utc = FILETIME { dwLowDateTime: n as u32, dwHighDateTime: (n >> 32) as u32 };
    let (mut a, mut b, mut there) = (SYSTEMTIME::default(), SYSTEMTIME::default(), FILETIME::default());
    // SAFETY: plain records, read and filled in.
    let fine = unsafe { FileTimeToSystemTime(&utc, &mut a) != 0 && SystemTimeToTzSpecificLocalTime(std::ptr::null(), &a, &mut b) != 0 && SystemTimeToFileTime(&b, &mut there) != 0 };
    let l = (there.dwHighDateTime as u64) << 32 | there.dwLowDateTime as u64;
    let far = |a: u64, b: u64| Duration::from_secs(a.saturating_sub(b) / 10_000_000);
    fine.then(|| (far(l, n), far(n, l)))
}
#[cfg(unix)]
fn away(t: SystemTime) -> Option<(Duration, Duration)> {
    // (`struct tm` begins with nine numbers; the seconds ahead of UTC follow on Linux and macOS alike.)
    #[repr(C)]
    struct Tm {
        parts: [i32; 9],
        ahead: std::ffi::c_long,
        zone: *const std::ffi::c_char,
    }
    unsafe extern "C" {
        fn localtime_r(t: *const i64, out: *mut Tm) -> *mut Tm;
    }
    let n = t.duration_since(UNIX_EPOCH).ok()?.as_secs() as i64;
    let mut out = Tm { parts: [0; 9], ahead: 0, zone: std::ptr::null() };
    // SAFETY: a moment to read and a record to fill in.
    if unsafe { localtime_r(&n, &mut out) }.is_null() {
        return None;
    }
    let s = out.ahead as i64;
    Some((Duration::from_secs(s.max(0) as u64), Duration::from_secs((-s).max(0) as u64)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_time_is_named_by_its_day() {
        let at = |s: u64| stamp_of(UNIX_EPOCH + Duration::from_secs(s));
        assert_eq!((at(0).as_str(), at(1_709_210_096).as_str(), at(1_760_529_600).as_str()), ("19700101-000000", "20240229-123456", "20251015-120000"));
        for s in [0, 951_782_400, 1_709_210_096, 1_767_225_599, 4_102_444_800] {
            assert_eq!(moment(&at(s)), Some(UNIX_EPOCH + Duration::from_secs(s)));
        }
        assert!(moment("nothing").is_none() && moment("2026").is_none());
        // By the PC's clock: at most fourteen hours away, whole quarters of an hour.
        let t = said("20240229-123456");
        assert!(t.starts_with("2024-02-29 ") || t.starts_with("2024-03-01 "), "{t}");
        assert!(["04", "19", "34", "49"].contains(&&t[t.len() - 2..]), "{t}");
        assert_eq!(said("a backup"), "a backup");
    }
}
