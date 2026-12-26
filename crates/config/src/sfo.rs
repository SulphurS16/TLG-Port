//! `param.sfo`: what a PS4 folder says about itself, names with a number or a text each. (From another port.)

use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(u32),
    Str(String),
}

pub type Sfo = HashMap<String, Value>;

/// None: it isn't one, or it is cut off. (Values that are neither numbers nor texts read as texts.)
pub fn parse(b: &[u8]) -> Option<Sfo> {
    let rd32 = |o: usize| b.get(o..o + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap()));
    let rd16 = |o: usize| b.get(o..o + 2).map(|s| u16::from_le_bytes(s.try_into().unwrap()));
    if rd32(0)? != 0x4653_5000 {
        return None;
    }
    let (keys, data, n) = (rd32(8)? as usize, rd32(12)? as usize, rd32(16)? as usize);
    let mut m = HashMap::new();
    for i in 0..n.min(1024) {
        let e = 20 + i * 16;
        let ko = keys + rd16(e)? as usize;
        let fmt = rd16(e + 2)?;
        let len = rd32(e + 4)? as usize;
        let off = data + rd32(e + 12)? as usize;
        let kb = b.get(ko..)?;
        let key = String::from_utf8_lossy(&kb[..kb.iter().position(|&c| c == 0).unwrap_or(kb.len())]).into_owned();
        let v = if fmt == 0x0404 {
            Value::Int(rd32(off)?)
        } else {
            let s = b.get(off..off.checked_add(len)?)?;
            let end = s.iter().position(|&c| c == 0).unwrap_or(s.len());
            Value::Str(String::from_utf8_lossy(&s[..end]).into_owned())
        };
        m.insert(key, v);
    }
    Some(m)
}

/// A value as text (nothing: empty).
pub fn text(m: &Sfo, key: &str) -> String {
    match m.get(key) {
        Some(Value::Str(s)) => s.clone(),
        Some(Value::Int(n)) => n.to_string(),
        None => String::new(),
    }
}
