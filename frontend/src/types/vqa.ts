export interface DetectedObjectOut {
  id: string;
  label: string;
  color: string;
  location: number[];
  text: string;
}

export interface AnalyzeResponse {
  session_id: string;
  filename: string;
  width: number;
  height: number;
  scene: string;
  caption: string;
  paragraph: string;
  knowledge_graph: {
    scene: string;
    classes: Record<string, unknown>;
    objects_flat: DetectedObjectOut[];
  };
  image_url: string;
  annotated_image_url: string;
  suggested_questions: string[];
  analysis_ms: number;
}

export interface AskResponse {
  session_id: string;
  question: string;
  answer: string;
  mode_used: string;
  confidence_source: string;
  neural_answer?: string | null;
  graph_answer?: string | null;
  latency_ms: number;
}
