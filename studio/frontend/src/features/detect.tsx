import { useEffect, useState } from "react";
import { PageHeader } from "../components.tsx";
import { useStudio } from "../state.ts";
import { Camera, Video } from "./media.tsx";
import { ImageDetect } from "./image.tsx";

const MODES = ["image", "video", "camera"] as const;

export function Detect() {
  const { path, navigate } = useStudio();
  const read = () => {
    const m = new URLSearchParams(location.search).get("mode");
    return MODES.find((x) => x === m) ?? "image";
  };
  const [mode, setMode] = useState(read);
  // A bare /detect link keeps the mode you were last in.
  useEffect(() => { if (path === "/detect" && location.search) setMode(read()); }, [path]);
  const choose = (m: typeof MODES[number]) => { setMode(m); navigate(`/detect?mode=${m}`); };
  return (
    <>
      <PageHeader title="Detect">
        <div className="segmented" role="tablist" aria-label="Detection input">
          {MODES.map((m) => <button key={m} type="button" role="tab" aria-selected={mode === m} onClick={() => choose(m)}>{m[0].toUpperCase() + m.slice(1)}</button>)}
        </div>
        <span className="spacer" />
      </PageHeader>
      <div hidden={mode !== "image"}><ImageDetect /></div>
      {/* Video and camera unmount when hidden so playback and capture stop. */}
      {path === "/detect" && mode === "video" && <Video />}
      {path === "/detect" && mode === "camera" && <Camera />}
    </>
  );
}
