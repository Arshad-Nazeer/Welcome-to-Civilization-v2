import React from 'react';
import { ShieldX, AlertTriangle, Eye, CheckCircle2, Ban } from 'lucide-react';

interface ActionBadgeProps {
  action: string;
  size?: 'sm' | 'md' | 'lg';
  showIcon?: boolean;
}

export const ActionBadge: React.FC<ActionBadgeProps> = ({
  action,
  size = 'md',
  showIcon = true,
}) => {
  const normAction = (action || '').toLowerCase();

  let colorClasses = 'bg-slate-800/80 text-slate-300 border-slate-700/80';
  let Icon = Eye;
  let label = action || 'Unknown';

  if (normAction.includes('remove') || normAction.includes('red')) {
    colorClasses = 'bg-rose-500/10 text-rose-300 border-rose-500/30';
    Icon = ShieldX;
    label = 'Remove';
  } else if (normAction.includes('hide') || normAction.includes('orange')) {
    colorClasses = 'bg-orange-500/10 text-orange-300 border-orange-500/30';
    Icon = AlertTriangle;
    label = 'Hide with warning';
  } else if (normAction.includes('flag') || normAction.includes('yellow')) {
    colorClasses = 'bg-amber-500/10 text-amber-300 border-amber-500/30';
    Icon = Eye;
    label = 'Flag for review';
  } else if (normAction.includes('allow') || normAction.includes('green')) {
    colorClasses = 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30';
    Icon = CheckCircle2;
    label = 'Allow';
  } else if (normAction.includes('unavail')) {
    colorClasses = 'bg-slate-800/50 text-slate-400 border-slate-700/50';
    Icon = Ban;
    label = 'Unavailable';
  }

  const sizeClasses = {
    sm: 'text-[11px] px-2 py-0.5 gap-1 font-medium',
    md: 'text-xs px-2.5 py-1 gap-1.5 font-medium',
    lg: 'text-sm px-3.5 py-1.5 gap-2 font-semibold',
  }[size];

  const iconSizes = {
    sm: 12,
    md: 14,
    lg: 16,
  }[size];

  return (
    <span
      className={`inline-flex items-center rounded-md border tracking-tight ${colorClasses} ${sizeClasses}`}
    >
      {showIcon && <Icon size={iconSizes} className="shrink-0" />}
      <span>{label}</span>
    </span>
  );
};
