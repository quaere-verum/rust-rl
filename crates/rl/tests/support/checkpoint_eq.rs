//! Compare complete checkpoint semantics without Burn-pack container ordering.
use burn::tensor::Bytes;
use burn_pack::Reader;
use rl::core::checkpoint::LearnerRecord;
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn unpack(bytes: Vec<u8>) -> Value {
    let reader = Reader::from_bytes(Bytes::from_bytes_vec(bytes)).unwrap();
    let scalars: BTreeMap<_, _> = reader
        .scalars()
        .iter()
        .map(|(k, v)| (k.clone(), format!("{v:?}")))
        .collect();
    let metadata: BTreeMap<_, _> = reader
        .metadata()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let tensors: BTreeMap<_, _> = reader
        .into_tensors()
        .unwrap()
        .into_iter()
        .map(|t| {
            let (name, dtype, shape, id, data) = t.into_parts().unwrap();
            (
                name,
                json!({"dtype":format!("{dtype:?}"),"shape":shape,"id":id,"bytes":data}),
            )
        })
        .collect();
    json!({"scalars":scalars,"metadata":metadata,"tensors":tensors})
}
#[allow(dead_code)]
pub fn normalized(record: &LearnerRecord) -> Value {
    let mut value = serde_json::to_value(record).unwrap();
    for model in value["models"].as_object_mut().unwrap().values_mut() {
        model["bytes"] = unpack(serde_json::from_value(model["bytes"].take()).unwrap());
    }
    for optimizer in value["optimizers"].as_object_mut().unwrap().values_mut() {
        *optimizer = unpack(serde_json::from_value(optimizer.take()).unwrap());
    }
    value
}

fn byte_vec(v: &Value) -> Option<Vec<u8>> {
    v.as_array()?
        .iter()
        .map(|x| u8::try_from(x.as_u64()?).ok())
        .collect()
}

fn close(a: f64, b: f64, abs: f64, rel: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= abs.max(rel * a.abs().max(b.abs()))
}

fn check_tensor_bytes(dtype: &str, a: &[u8], b: &[u8], abs: f64, rel: f64, path: &str) {
    assert_eq!(a.len(), b.len(), "{path}: tensor byte length mismatch");
    match dtype {
        "F32" => {
            assert_eq!(a.len() % 4, 0, "{path}: misaligned F32 tensor");
            for (i, (x, y)) in a.chunks_exact(4).zip(b.chunks_exact(4)).enumerate() {
                let lhs = f64::from(f32::from_le_bytes(x.try_into().unwrap()));
                let rhs = f64::from(f32::from_le_bytes(y.try_into().unwrap()));
                assert!(
                    close(lhs, rhs, abs, rel),
                    "{path}[{i}]: {lhs} != {rhs} (diff={})",
                    (lhs - rhs).abs()
                );
            }
        }
        "F64" => {
            assert_eq!(a.len() % 8, 0, "{path}: misaligned F64 tensor");
            for (i, (x, y)) in a.chunks_exact(8).zip(b.chunks_exact(8)).enumerate() {
                let lhs = f64::from_le_bytes(x.try_into().unwrap());
                let rhs = f64::from_le_bytes(y.try_into().unwrap());
                assert!(
                    close(lhs, rhs, abs, rel),
                    "{path}[{i}]: {lhs} != {rhs} (diff={})",
                    (lhs - rhs).abs()
                );
            }
        }
        _ => assert_eq!(a, b, "{path}: non-float tensor bytes mismatch"),
    }
}

/// Recursively compare JSON values allowing cross-platform libm rounding on
/// floating-point numbers and unpacked F32/F64 tensor payloads while keeping
/// all structure, keys, booleans, strings and integer indices strictly equal.
#[allow(dead_code)]
pub fn assert_json_close(actual: &Value, expected: &Value, abs: f64, rel: f64, path: &str) {
    match (actual, expected) {
        (Value::Null, Value::Null) => {}
        (Value::Bool(a), Value::Bool(b)) => assert_eq!(a, b, "{path}"),
        (Value::String(a), Value::String(b)) => assert_eq!(a, b, "{path}"),
        (Value::Number(a), Value::Number(b)) => {
            if let (Some(x), Some(y)) = (a.as_i64(), b.as_i64()) {
                assert_eq!(x, y, "{path}");
            } else if let (Some(x), Some(y)) = (a.as_u64(), b.as_u64()) {
                assert_eq!(x, y, "{path}");
            } else {
                let x = a.as_f64().unwrap();
                let y = b.as_f64().unwrap();
                assert!(
                    close(x, y, abs, rel),
                    "{path}: {x} != {y} (diff={})",
                    (x - y).abs()
                );
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path}: array length mismatch");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_json_close(x, y, abs, rel, &format!("{path}[{i}]"));
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.len(), b.len(), "{path}: object key count mismatch");
            let tensor_dtype = a
                .get("dtype")
                .and_then(Value::as_str)
                .filter(|_| a.contains_key("bytes") && a.contains_key("shape"));
            for (k, v) in a {
                let other = b
                    .get(k)
                    .unwrap_or_else(|| panic!("{path}: missing key {k}"));
                if k == "bytes"
                    && let Some(dtype) = tensor_dtype
                    && let (Some(x), Some(y)) = (byte_vec(v), byte_vec(other))
                {
                    check_tensor_bytes(dtype, &x, &y, abs, rel, &format!("{path}.{k}"));
                    continue;
                }
                assert_json_close(v, other, abs, rel, &format!("{path}.{k}"));
            }
        }
        _ => panic!("{path}: JSON type mismatch: {actual} vs {expected}"),
    }
}
