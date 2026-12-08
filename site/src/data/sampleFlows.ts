// The flows of the samples (samples/*/README.md), drawn by src/components/SampleFlow.astro.
// kind: "model" runs on the NPU, "step" is the program's own, "io" is an input or an output.
// Edges go from the right side of a node to the left side of the next unless `via` gives the points
// in between and `from`/`to` sides say otherwise (r, l, t, b).

export type Kind = "model" | "step" | "io";
export interface FlowNode {
  id: string;
  x: number;
  y: number;
  w?: number;
  kind: Kind;
  label: { en: string; ja: string };
  sub?: { en: string; ja: string };
}
export interface FlowEdge {
  a: string;
  b: string;
  from?: "r" | "l" | "t" | "b";
  to?: "r" | "l" | "t" | "b";
  via?: [number, number][];
  dashed?: boolean;
  both?: boolean;
  label?: { en: string; ja: string };
  labelAt?: [number, number];
  anchor?: "start" | "middle" | "end";
}
export interface FlowLane {
  y: number;
  h: number;
  label: { en: string; ja: string };
}
export interface Flow {
  height: number;
  title: { en: string; ja: string };
  nodes: FlowNode[];
  edges: FlowEdge[];
  lanes?: FlowLane[];
}

const t = (en: string, ja: string) => ({ en, ja });

export const flows: Record<string, Flow> = {
  interpreter: {
    height: 210,
    title: t("interpreter: speech in, speech out in another language", "interpreter: 話した声を、別の言語の声に"),
    nodes: [
      { id: "mic", x: 6, y: 24, kind: "io", label: t("mic", "マイク"), sub: t("or a recording", "または録音") },
      { id: "vad", x: 156, y: 24, kind: "step", label: t("vad", "vad"), sub: t("cut into utterances", "発話に切る") },
      { id: "hear", x: 306, y: 24, kind: "model", label: t("transcribe", "transcribe"), sub: t("Cohere Transcribe", "Cohere Transcribe") },
      { id: "heard", x: 456, y: 24, kind: "step", label: t("heard", "heard"), sub: t("print what was said", "聞いたものを表示") },
      { id: "cmd", x: 606, y: 24, kind: "step", label: t("commands", "commands"), sub: t("catch spoken commands", "話したコマンドを拾う") },
      { id: "trans", x: 156, y: 128, kind: "model", label: t("translate", "translate"), sub: t("PLaMo 3 Translate", "PLaMo 3 Translate") },
      { id: "said", x: 306, y: 128, kind: "step", label: t("said", "said"), sub: t("print the translation", "訳を表示") },
      { id: "say", x: 456, y: 128, kind: "model", label: t("speech", "speech"), sub: t("LFM3-Audio", "LFM3-Audio") },
      { id: "out", x: 606, y: 128, kind: "io", label: t("out", "out"), sub: t("speaker or a WAV", "スピーカーか WAV") },
    ],
    edges: [
      { a: "mic", b: "vad" },
      { a: "vad", b: "hear" },
      { a: "hear", b: "heard" },
      { a: "heard", b: "cmd" },
      { a: "cmd", b: "trans", from: "b", to: "t", via: [[676, 104], [226, 104]] },
      { a: "trans", b: "said" },
      { a: "said", b: "say", label: t("Keep(4)", "Keep(4)"), labelAt: [438, 124] },
      { a: "say", b: "out" },
    ],
  },
  "voice-agent": {
    height: 270,
    title: t("voice-agent: a voice assistant called by its name", "voice-agent: 名前で呼ぶ音声アシスタント"),
    nodes: [
      { id: "mic", x: 6, y: 24, w: 96, kind: "io", label: t("mic", "マイク") },
      { id: "vad", x: 114, y: 24, w: 96, kind: "step", label: t("vad", "vad"), sub: t("utterances", "発話に切る") },
      { id: "hear", x: 222, y: 24, w: 100, kind: "model", label: t("transcribe", "transcribe"), sub: t("Cohere Transcribe", "Cohere Transcribe") },
      { id: "name", x: 334, y: 24, w: 100, kind: "step", label: t("name?", "名前?"), sub: t("called by name?", "名前で呼ばれた?") },
      { id: "short", x: 446, y: 24, w: 108, kind: "step", label: t("shortcut", "ショートカット"), sub: t("time, timers", "時刻、タイマー") },
      { id: "say", x: 566, y: 24, w: 90, kind: "model", label: t("speech", "speech"), sub: t("Supertonic 3", "Supertonic 3") },
      { id: "spk", x: 668, y: 24, w: 86, kind: "io", label: t("speaker", "スピーカー") },
      { id: "chat", x: 334, y: 140, w: 120, kind: "model", label: t("chat model", "チャットのモデル"), sub: t("LFM3-1.7B", "LFM3-1.7B") },
      { id: "tools", x: 324, y: 214, w: 140, kind: "step", label: t("tools", "ツール"), sub: t("weather, news, Wikipedia", "天気、ニュース、Wikipedia") },
      { id: "sent", x: 486, y: 140, w: 120, kind: "step", label: t("sentences", "文に分ける"), sub: t("speak as it writes", "書くそばから話す") },
    ],
    edges: [
      { a: "mic", b: "vad" },
      { a: "vad", b: "hear" },
      { a: "hear", b: "name" },
      { a: "name", b: "short" },
      { a: "short", b: "say" },
      { a: "say", b: "spk" },
      { a: "name", b: "chat", from: "b", to: "t", via: [[384, 104]], label: t("anything else", "それ以外"), labelAt: [420, 122] },
      { a: "chat", b: "tools", from: "b", to: "t", both: true },
      { a: "chat", b: "sent" },
      { a: "sent", b: "say", from: "t", to: "b", via: [[546, 104], [611, 104]] },
    ],
  },
  parallax: {
    height: 290,
    title: t("parallax: a picture that turns with your head", "parallax: 頭の動きで回る絵"),
    lanes: [
      { y: 14, h: 76, label: t("calls, in turns", "呼び出し (交代で)") },
      { y: 100, h: 76, label: t("a network, kept running", "動き続けるネットワーク") },
      { y: 186, h: 76, label: t("the window", "窓") },
    ],
    nodes: [
      { id: "pic", x: 110, y: 26, w: 110, kind: "io", label: t("the picture", "絵") },
      { id: "depth", x: 238, y: 26, w: 120, kind: "model", label: t("depth", "深度"), sub: t("Depth Anything 3", "Depth Anything 3") },
      { id: "cut", x: 376, y: 26, w: 120, kind: "step", label: t("layers", "レイヤー"), sub: t("cut by depth", "深度で切る") },
      { id: "behind", x: 514, y: 26, w: 140, kind: "model", label: t("what is behind", "隠れていた部分"), sub: t("FLUX.2 klein", "FLUX.2 klein") },
      { id: "cam", x: 110, y: 112, w: 100, kind: "io", label: t("camera", "カメラ") },
      { id: "faces", x: 226, y: 112, w: 100, kind: "model", label: t("faces", "顔"), sub: t("YuNet", "YuNet") },
      { id: "head", x: 342, y: 112, w: 100, kind: "step", label: t("head", "頭"), sub: t("where it is", "位置") },
      { id: "steady", x: 458, y: 112, w: 100, kind: "step", label: t("steady", "steady"), sub: t("smooth it", "なめらかに") },
      { id: "view", x: 574, y: 112, w: 100, kind: "step", label: t("view", "見え方") },
      { id: "win", x: 342, y: 198, w: 216, kind: "io", label: t("the window", "窓"), sub: t("drawn 60 times a second", "1 秒に 60 回描く") },
    ],
    edges: [
      { a: "pic", b: "depth" },
      { a: "depth", b: "cut" },
      { a: "cut", b: "behind" },
      { a: "cam", b: "faces", label: t("newest frame", "最新のフレーム"), labelAt: [218, 172] },
      { a: "faces", b: "head" },
      { a: "head", b: "steady" },
      { a: "steady", b: "view" },
      { a: "view", b: "win", from: "b", to: "t", via: [[624, 186], [500, 186]] },
      { a: "behind", b: "win", from: "r", to: "r", via: [[700, 49], [700, 221]], dashed: true, label: t("the layers", "レイヤー"), labelAt: [704, 150] },
    ],
  },
  layers: {
    height: 200,
    title: t("layers: a picture into layers, for Photoshop", "layers: 絵をレイヤーに分けて PSD に"),
    nodes: [
      { id: "pic", x: 6, y: 30, w: 110, kind: "io", label: t("the picture", "絵") },
      { id: "depth", x: 134, y: 30, w: 120, kind: "model", label: t("depth", "深度"), sub: t("Depth Anything 3", "Depth Anything 3") },
      { id: "cut", x: 272, y: 30, w: 128, kind: "step", label: t("cut", "切り出す"), sub: t("the nearest layer", "一番手前のレイヤー") },
      { id: "paint", x: 418, y: 30, w: 120, kind: "step", label: t("paint it over", "塗りつぶす"), sub: t("where it was", "そこを") },
      { id: "behind", x: 556, y: 30, w: 140, kind: "model", label: t("draw what is behind", "後ろを描く"), sub: t("FLUX.2 klein", "FLUX.2 klein") },
      { id: "psd", x: 556, y: 140, w: 140, kind: "io", label: t("PSD", "PSD"), sub: t("a layer each, filled in", "レイヤーごと、補って") },
    ],
    edges: [
      { a: "pic", b: "depth" },
      { a: "depth", b: "cut" },
      { a: "cut", b: "paint" },
      { a: "paint", b: "behind" },
      { a: "behind", b: "depth", from: "b", to: "b", via: [[626, 112], [194, 112]], label: t("the picture without that layer: again", "そのレイヤーを除いた絵で、もう一度"), labelAt: [410, 106] },
      { a: "behind", b: "psd", from: "b", to: "t", dashed: true, label: t("when every layer is cut", "全部のレイヤーを切ったら"), labelAt: [618, 132], anchor: "end" },
    ],
  },
};
