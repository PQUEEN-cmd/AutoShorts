import { useState } from "react";
import { useApi } from "../hooks";

type Stage = { job_id: number; attempt: number; stage: string; outcome: string; wall_s: number; queue_wait_s: number | null;
  details: { variant?: string; status?: string; profile?: string; encoder?: string; device?: string; master_s?: number;
    sampled_tree_cpu_s?: number; assembly_path?: string; stage_seconds?: Record<string, number>;
    gpu_oom_fallback?: boolean; sampled_tree_rss_mib?: number; sampled_device_used_mib?: Record<string, number> } };
type Report = { performance: { run_id?: number; first_review_s?: number; first_preview_ready_s?: number; all_review_s?: number; stages?: Stage[] };
  reviews: unknown[]; top_count: number; top_use: number; review_s_per_use: number | null };

const seconds = (n?: number | null) => n == null ? "—" : n.toFixed(1) + " s";

export function StudioReport({ videoId }: { videoId: number }) {
  const [open, setOpen] = useState(false);
  const path = `/videos/${videoId}/studio`;
  const { data, error } = useApi<Report>(open ? path : null, 5000);
  return <details className="card mb-3 p-3" onToggle={e => setOpen(e.currentTarget.open)}>
    <summary className="cursor-pointer">เวลาประมวลผลและผลรีวิว</summary>
    {error && <p>{error}</p>}
    {data && <div className="mt-3 space-y-2 text-sm">
      <p>พร้อมเปิด Preview แรก {seconds(data.performance.first_preview_ready_s)} · คลิปแรกผ่าน QC {seconds(data.performance.first_review_s)} · ครบทุกคลิป {seconds(data.performance.all_review_s)}</p>
      <p>มุกที่เลือกใช้ในอันดับแรก {data.top_use}/{data.top_count} · ผลรีวิวที่บันทึก {data.reviews.length} · เวลาหน้ารีวิวต่อคลิปที่เลือกใช้ {seconds(data.review_s_per_use)}</p>
      <div className="overflow-x-auto"><table><thead><tr>{["ขั้นตอน", "รอคิวของงาน", "เวลา", "CPU (s)", "RAM (MiB)", "GPU / encoder"].map(t => <th key={t} className="p-2">{t}</th>)}</tr></thead>
      <tbody>{data.performance.stages?.map((s, i) => <tr key={i}>
        <td>{s.stage} {s.details.variant} {s.details.status || (s.outcome === "done" ? "" : s.outcome)}</td>
        <td>{seconds(s.queue_wait_s)}</td><td>{seconds(s.wall_s)} {s.details.master_s != null && `(master ${seconds(s.details.master_s)})`}</td>
        <td>{seconds(s.details.sampled_tree_cpu_s)}</td><td>{s.details.sampled_tree_rss_mib ?? "—"}</td><td>{[s.details.profile, s.details.assembly_path, s.details.encoder || s.details.device,
          s.details.gpu_oom_fallback && "GPU OOM → CPU",
          ...Object.entries(s.details.sampled_device_used_mib || {}).map(([id, mib]) => `GPU ${id}: ${mib} MiB`)].filter(Boolean).join(" · ") || "—"}</td>
      </tr>)}</tbody></table></div>
      <a className="underline" href={`/api${path}`} download={`studio-${videoId}.json`}>ดาวน์โหลด JSON</a>
    </div>}
  </details>;
}
