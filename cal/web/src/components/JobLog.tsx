import type { Job } from "../contract";
import { useRC } from "../store/context";
import { message, stages } from "../lib/presentation";

const actions = { design: "Filter design", load: "Calibration update", verify: "Verification", scan: "Device scan" };
const recovery = {
  design: "Review the included measurements and filter settings.",
  load: "Check the active calibration in Audivane DSP.",
  verify: "Check the loaded design and measured spots.",
  scan: "Check that your devices are connected and rescan.",
};

export function JobLog({ job }: { job: Job | null | undefined }) {
  const { state } = useRC();
  if (!job) return null;
  const readings = job.kind === "load" ? stages(state.jobLines[job.id] ?? []) : [];
  const failed = job.status === "failed";
  return <section className="rc-card rc-stack" role="status">
    <div className="rc-row">
      <strong>{actions[job.kind]}</strong>
      <span className={`rc-tag ${failed ? "rc-bad" : job.status === "done" ? "rc-ok" : ""}`}>
        {failed ? "Failed" : job.status === "done" ? "Complete" : "In progress"}
      </span>
    </div>
    {failed && <p className="rc-small rc-bad-text">{message(job.error || recovery[job.kind], recovery[job.kind])}</p>}
    {readings.map(({ label, enabled, gain }, i) => <div key={i} className="rc-row">
      <span>{label}</span>
      <span className="rc-num rc-small">{gain} dB</span>
      <span className="rc-tag">{enabled ? "On" : "Off"}</span>
    </div>)}
  </section>;
}

export function latestJob(jobs: Job[], kind: Job["kind"]): Job | null {
  let best: Job | null = null;
  for (const j of jobs) if (j.kind === kind && (!best || j.started > best.started)) best = j;
  return best;
}
