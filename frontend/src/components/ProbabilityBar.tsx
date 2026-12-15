import React from 'react';

interface ProbabilityBarProps {
  label: string;
  probability: number;
  threshold: number;
  normalizedScore: number;
  isFired: boolean;
}

const LABEL_METADATA: Record<string, { tier: 'critical' | 'moderate' | 'base'; desc: string }> = {
  threat: { tier: 'critical', desc: 'Direct threats of physical harm or violence' },
  identity_hate: { tier: 'critical', desc: 'Attacks targeting identity, race, religion, sexual orientation' },
  severe_toxic: { tier: 'critical', desc: 'Extremely aggressive, abusive harassment' },
  insult: { tier: 'moderate', desc: 'Disparaging, demeaning, or inflammatory remarks' },
  obscene: { tier: 'moderate', desc: 'Vulgar, sexually explicit, or profane terminology' },
  toxic: { tier: 'base', desc: 'General rude, aggressive, or uncivil rhetoric' },
};

export const ProbabilityBar: React.FC<ProbabilityBarProps> = ({
  label,
  probability,
  threshold,
  isFired,
}) => {
  const meta = LABEL_METADATA[label] || { tier: 'base', desc: label };
  const pClamped = Math.min(Math.max(probability, 0.0), 1.0);
  const pPercent = pClamped * 100;
  const tPercent = Math.min(Math.max(threshold, 0.0), 1.0) * 100;

  // Determine bar fill color
  let barColor = 'bg-slate-700';
  if (isFired) {
    if (meta.tier === 'critical') barColor = 'bg-rose-500';
    else if (meta.tier === 'moderate') barColor = 'bg-amber-500';
    else barColor = 'bg-blue-500';
  }

  const tierColors = {
    critical: 'text-rose-400 bg-rose-500/10 border-rose-500/20',
    moderate: 'text-amber-400 bg-amber-500/10 border-amber-500/20',
    base: 'text-slate-400 bg-slate-800/40 border-slate-700/50',
  }[meta.tier];

  return (
    <div className="flex flex-col gap-1.5 p-3 rounded-lg bg-[#0c0f17] border border-white/[0.06] hover:border-white/[0.12] transition-colors">
      <div className="flex items-center justify-between text-xs">
        <div className="flex items-center gap-2">
          <span className="font-medium text-slate-200 capitalize tracking-tight">
            {label.replace('_', ' ')}
          </span>
          <span className={`px-1.5 py-0.2 rounded text-[10px] uppercase font-mono font-semibold tracking-wider border ${tierColors}`}>
            {meta.tier}
          </span>
        </div>

        <div className="flex items-center gap-3">
          <span className="text-[11px] font-mono text-slate-400">
            Threshold: <strong className="text-slate-300 font-normal">{(threshold * 100).toFixed(0)}%</strong>
          </span>
          <span className="font-mono text-xs font-semibold text-white tabular-nums">
            {pPercent.toFixed(1)}%
          </span>
          {isFired ? (
            <span className="text-[10px] uppercase font-mono font-semibold px-1.5 py-0.2 rounded bg-rose-500/15 text-rose-300 border border-rose-500/30">
              Triggered
            </span>
          ) : (
            <span className="text-[10px] uppercase font-mono text-slate-500 px-1.5 py-0.2 rounded bg-slate-800/40 border border-slate-700/40">
              Safe
            </span>
          )}
        </div>
      </div>

      {/* Probability Track with Calibrated Threshold Tick */}
      <div className="relative w-full bg-[#07090e] rounded-full h-2 overflow-hidden border border-white/[0.06]">
        {/* Fill */}
        <div
          className={`h-full rounded-full ${barColor} transition-all duration-300 ease-out`}
          style={{ width: `${pPercent}%` }}
        />

        {/* Threshold indicator marker */}
        <div
          className="absolute top-0 bottom-0 w-0.5 bg-white/70 z-10"
          style={{ left: `${tPercent}%` }}
          title={`Decision Threshold: ${(threshold * 100).toFixed(1)}%`}
        />
      </div>
    </div>
  );
};
