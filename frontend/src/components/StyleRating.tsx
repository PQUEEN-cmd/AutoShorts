import { useEffect, useRef, useState } from "react";
import { api, type Clip, type StyleVerdict } from "../api";
import { useToast } from "./ui";

const choices: [StyleVerdict, string][] = [["use", "ใช้เลย"], ["recut", "ต้องตัดใหม่"], ["not_funny", "ไม่ขำ"]];

export function StyleRating({ clip }: { clip: Clip }) {
  const toast = useToast();
  const [selected, setSelected] = useState(clip.style_verdict);
  const [busy, setBusy] = useState(false);
  const elapsed = useRef(0);
  const start = useRef<number | null>(null);
  useEffect(() => {
    function tick() {
      const now = performance.now();
      if (start.current !== null) elapsed.current += now - start.current;
      start.current = document.visibilityState === "visible" && document.hasFocus() ? now : null;
    }
    tick();
    window.addEventListener("focus", tick);
    window.addEventListener("blur", tick);
    document.addEventListener("visibilitychange", tick);
    return () => {
      window.removeEventListener("focus", tick);
      window.removeEventListener("blur", tick);
      document.removeEventListener("visibilitychange", tick);
    };
  }, []);
  async function rate(verdict: StyleVerdict) {
    setBusy(true);
    const ms = elapsed.current + (start.current === null ? 0 : performance.now() - start.current);
    try {
      await api.put(`/clips/${clip.id}/style-review`, { verdict, active_seconds: Math.round(ms / 100) / 10 });
      setSelected(verdict);
      toast("ok", "บันทึกผลรีวิวแล้ว");
    } catch (e) {
      toast("err", (e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return <fieldset className="mt-3" disabled={busy}>
    <legend className="mb-1 text-xs text-dim">มุกนี้เข้ากับช่องไหม</legend>
    <div className="flex flex-wrap gap-2">{choices.map(([value, label]) =>
      <button key={value} type="button" aria-pressed={selected === value}
        className={selected === value ? "btn-primary" : "btn-outline"} onClick={() => rate(value)}>{label}</button>)}</div>
  </fieldset>;
}
