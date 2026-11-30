//! Lenient JSON accessors: imported sheep come from hand-edited files and
//! older versions, so a wrong type falls back to the default the way the
//! original's `+x || 0` coercions did, rather than rejecting the file.

use serde_json::Value;

pub fn num(v: Option<&Value>, def: f64) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().filter(|x| x.is_finite()).unwrap_or(def),
        Some(Value::String(s)) => s.trim().parse::<f64>().ok().filter(|x| x.is_finite()).unwrap_or(def),
        Some(Value::Bool(b)) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
        _ => def,
    }
}

pub fn u32_or(v: Option<&Value>, def: u32) -> u32 {
    match v {
        Some(x) if !x.is_null() => {
            let f = num(Some(x), f64::NAN);
            if f.is_finite() {
                // `>>> 0` semantics: wrap modulo 2^32
                (f.trunc() as i64).rem_euclid(1 << 32) as u32
            } else {
                def
            }
        }
        _ => def,
    }
}

pub fn bool_or(v: Option<&Value>, def: bool) -> bool {
    match v {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map_or(def, |x| x != 0.0),
        Some(Value::Null) | None => def,
        Some(Value::String(s)) => !s.is_empty(),
        _ => def,
    }
}

pub fn str_or(v: Option<&Value>, def: &str) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        _ => def.to_string(),
    }
}

pub fn arr6(v: Option<&Value>) -> Option<[f64; 6]> {
    let a = v?.as_array()?;
    if a.len() != 6 {
        return None;
    }
    let mut out = [0.0; 6];
    for (i, x) in a.iter().enumerate() {
        out[i] = num(Some(x), 0.0);
    }
    Some(out)
}
