import { useMemo, useRef, useState } from "react";
import type { Clip } from "../api";
import { useApi } from "../hooks";
import { layout, usePiecePlayback } from "../hooksVirtual";
import { OverlayPreview, type OverlaySpec } from "./OverlayPreview";

type Preview = {
  source_url: string;
  segments: [number, number, string, number][];
  words: Clip["words"];
  overlay: OverlaySpec;
};

export function SourcePreview({ momentId }: { momentId: number }) {
  const openedAt = useRef(performance.now());
  const { data, error } = useApi<Preview>(`/moments/${momentId}/preview`);
  if (error) return <p role="alert" className="text-sm text-bad">{error}</p>;
  return data ? <Player plan={data} openedAt={openedAt.current} /> : <p className="text-xs text-dim">Loading preview…</p>;
}

function Player({ plan, openedAt }: { plan: Preview; openedAt: number }) {
  const video = useRef<HTMLVideoElement>(null);
  const pieces = useMemo(() => layout(plan.segments.map(([b0, b1, kind]) => ({ b0, b1, kind }))), [plan]);
  const { clock, dur, seek } = usePiecePlayback(video, pieces, false);
  const [playing, setPlaying] = useState(false);
  const [failed, setFailed] = useState(false);
  const [ready, setReady] = useState(false);
  const [position, setPosition] = useState(0);
  const [firstFrameMs, setFirstFrameMs] = useState<number | null>(null);
  const firstFrame = () => {
    const el = video.current;
    if (!el || el.seeking || el.readyState < 2 || !pieces.length || Math.abs(el.currentTime - pieces[0].b0) > 0.06) return;
    const elapsed = Math.round(performance.now() - openedAt);
    setFirstFrameMs(previous => previous ?? elapsed);
    setReady(true);
  };

  async function play() {
    const el = video.current;
    if (!el) return;
    if (!el.paused) { el.pause(); return; }
    if (clock.current.v >= dur - 0.05) seek(0);
    try { await el.play(); } catch { setFailed(true); }
  }

  return <div className="mt-3 space-y-2">
    <div className="relative aspect-[9/16] w-full max-w-60 overflow-hidden rounded-lg bg-black">
      <video ref={video} src={plan.source_url} preload="auto" playsInline
        className="h-full w-full object-contain" onLoadedMetadata={() => { seek(0); firstFrame(); }} onLoadedData={firstFrame} onSeeked={firstFrame}
        onTimeUpdate={() => setPosition(clock.current.v)} onPause={() => setPlaying(false)}
        onPlay={() => setPlaying(true)} onError={() => setFailed(true)} />
      {ready && <OverlayPreview spec={plan.overlay} words={plan.words} edits={{}} video={video}
        clock={clock} sourcePlayback />}
    </div>
    {failed ? <p role="alert" className="text-xs text-warn">Browser playback is unavailable. Render the selected clip to review it.</p> :
      <div className="flex items-center gap-2">
        <button className="btn-outline" disabled={!ready || !pieces.length} onClick={play}>{playing ? "Pause" : "Play"}</button>
        <input type="range" aria-label="Position in preview" min={0} max={dur} step="0.01" value={position}
          onChange={e => { const t = Number(e.target.value); seek(t); setPosition(t); }} disabled={!ready} />
      </div>}
    <p className="text-xs text-dim">Source preview · cuts, captions and hook. Framing, narration and sound effects appear in the render.
      {firstFrameMs !== null && ` First frame ready in ${(firstFrameMs / 1000).toFixed(2)} s.`}</p>
  </div>;
}
