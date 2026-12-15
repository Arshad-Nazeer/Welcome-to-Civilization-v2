import React from 'react';
import type { SeverityInfo } from '../types/api';

interface SeverityMeterProps {
  severity: SeverityInfo;
  size?: 'sm' | 'md' | 'lg';
}

export const SeverityMeter: React.FC<SeverityMeterProps> = ({
  severity,
}) => {
  const score = severity?.score ?? 0.0;
  const band = severity?.band ?? 'Low';
  const percentage = Math.min(Math.max((score / 10.0) * 100, 0), 100);

  let barColor = 'bg-emerald-500';
  let badgeColor = 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20';

  if (band === 'Medium') {
    barColor = 'bg-amber-500';
    badgeColor = 'bg-amber-500/10 text-amber-400 border-amber-500/20';
  } else if (band === 'High') {
    barColor = 'bg-orange-500';
    badgeColor = 'bg-orange-500/10 text-orange-400 border-orange-500/20';
  } else if (band === 'Critical') {
    barColor = 'bg-rose-500';
    badgeColor = 'bg-rose-500/10 text-rose-300 border-rose-500/30';
  }

  return (
    <div className="flex flex-col gap-1.5 w-full">
      <div className="flex items-center justify-between text-xs">
        <span className="text-slate-400 text-[11px] font-medium tracking-wide uppercase">Severity</span>
        <div className="flex items-center gap-1.5">
          <span className="font-mono text-xs font-semibold text-white tabular-nums">
            {score.toFixed(1)} <span className="text-slate-500 font-normal text-[10px]">/ 10</span>
          </span>
          <span className={`px-1.5 py-0.2 rounded text-[10px] font-medium border ${badgeColor}`}>
            {band}
          </span>
        </div>
      </div>

      {/* Progress Track */}
      <div className="relative w-full bg-[#0a0d14] rounded-full h-1.5 overflow-hidden border border-white/[0.06]">
        <div
          className={`h-full rounded-full ${barColor} transition-all duration-300 ease-out`}
          style={{ width: `${percentage}%` }}
        />
      </div>
    </div>
  );
};
