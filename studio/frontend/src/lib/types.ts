export interface Detection { class_id: number; class_name: string; score: number; xyxy_original_pixels: number[] }
export interface Prediction {
  model_id: string; version: string; backend: string; device: string; precision: string;
  input_shape: number[]; original_shape: number[]; detections: Detection[];
  timing_ms: Record<string, number>; warnings: string[]; source: string;
}
export interface Model {
  id: string; names: string[]; input_shape: number[]; backend: string; device: string; precision: string;
  fixed_input: boolean; warnings: string[]; architecture: string; file: string; file_bytes: number;
  sha256: string; parameters: number | null;
}
export interface Overview {
  version: string; mode: string; tools: boolean; python: string; torch: string; gpu: string | null;
  loaded_models: number; registry: { id: string; published: boolean; installed: boolean }[];
}
export interface Field {
  key: string; label: string; default: string; required: boolean; choices: string[]; kind: string; hint: string;
}
export interface Tool { type: string; title: string; about: string; fields: Field[] }
export interface Table { title: string; columns: string[]; rows: string[][] }
export interface Job {
  id: string; type: string; status: string; phase: string | null; error: string | null; seconds: number | null;
  command: string; artifacts: string[]; log?: string[]; result?: any; tables?: Table[];
}
