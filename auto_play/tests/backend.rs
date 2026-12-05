//! llama-server request/response handling and checkpoint manifests (no network).

use auto_play::backend::{ModelManifest, StepRequest, llama_server::{build_body, parse_body}};
use image::{Rgb, RgbImage};

#[test]
fn manifest_parses_export_output() {
    let json = r#"{"model":"lfm3_vl","base":"LiquidAI/LFM3-VL-2B","revision":"abc","quant":"Q4_K_M",
        "frames":4,"image_size":[640,360],"spec_version":"0","action_token_ids":{"<|action_start|>":1},
        "model_file":"model.gguf","mmproj_file":"mmproj.gguf"}"#;
    let m: ModelManifest = serde_json::from_str(json).unwrap();
    assert_eq!(m.frames, 4);
    assert_eq!(m.image_size, [640, 360]);
    assert_eq!(m.spec_version, "0");
}

#[test]
fn body_has_images_then_instruction_like_training() {
    let frames = vec![RgbImage::from_pixel(640, 360, Rgb([1, 2, 3])); 2];
    let req = StepRequest { frames, instruction: "open the chest".into(), max_tokens: 64 };
    let b = build_body(&req).unwrap();
    let content = b["messages"][0]["content"].as_array().unwrap();
    assert_eq!(content.len(), 3);
    assert_eq!(content[0]["type"], "image_url");
    assert!(content[1]["image_url"]["url"].as_str().unwrap().starts_with("data:image/png;base64,"));
    assert_eq!(content[2], serde_json::json!({"type": "text", "text": "open the chest"}));
    assert_eq!(b["temperature"], 0.0);
    assert_eq!(b["chat_template_kwargs"]["enable_thinking"], false);
    assert_eq!(b["max_tokens"], 64);
}

#[test]
fn response_text_is_extracted_and_trimmed() {
    let body = serde_json::json!({"choices": [{"message": {"content": " <|action_start|>0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>\n"}}]});
    assert_eq!(parse_body(&body).unwrap(), "<|action_start|>0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>");
    assert!(parse_body(&serde_json::json!({"error": "x"})).is_err());
}
