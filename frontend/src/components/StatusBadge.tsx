import type {
  DocumentStatus,
  HealthStatus,
  JobStatus,
  VisualIndexStatus,
} from "../api/types";

type BadgeStatus = DocumentStatus | JobStatus | HealthStatus | VisualIndexStatus;

const STATUS_STYLES: Record<BadgeStatus, string> = {
  ok: "border-emerald-200 bg-emerald-50 text-emerald-800",
  ready: "border-emerald-200 bg-emerald-50 text-emerald-800",
  indexed: "border-emerald-200 bg-emerald-50 text-emerald-800",
  queued: "border-slate-200 bg-slate-100 text-slate-700",
  pending: "border-slate-200 bg-slate-100 text-slate-700",
  processing: "border-sky-200 bg-sky-50 text-sky-800",
  degraded: "border-amber-200 bg-amber-50 text-amber-800",
  failed: "border-rose-200 bg-rose-50 text-rose-800",
  unavailable: "border-rose-200 bg-rose-50 text-rose-800",
};

interface StatusBadgeProps {
  status: BadgeStatus;
}

export function StatusBadge({ status }: StatusBadgeProps) {
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium capitalize ${STATUS_STYLES[status]}`}
    >
      {status}
    </span>
  );
}
