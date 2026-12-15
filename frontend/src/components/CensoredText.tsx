import React, { useState } from 'react';
import type { CensorSegment } from '../types/api';

interface CensoredTextProps {
  segments?: CensorSegment[];
  originalText: string;
  globalCensor?: boolean;
  globalCensorEnabled?: boolean;
  className?: string;
}

export const CensoredText: React.FC<CensoredTextProps> = ({
  segments,
  originalText,
  globalCensor = true,
  globalCensorEnabled,
  className = '',
}) => {
  const isCensorActive = globalCensorEnabled !== undefined ? globalCensorEnabled : globalCensor;
  const [revealedIndices, setRevealedIndices] = useState<Record<number, boolean>>({});

  if (!isCensorActive || !segments || segments.length === 0) {
    return <span className={`whitespace-pre-wrap ${className}`}>{originalText}</span>;
  }

  const toggleWord = (index: number) => {
    setRevealedIndices((prev) => ({
      ...prev,
      [index]: !prev[index],
    }));
  };

  return (
    <span className={`whitespace-pre-wrap leading-relaxed ${className}`}>
      {segments.map((seg, idx) => {
        if (!seg.censored) {
          return <React.Fragment key={idx}>{seg.text}</React.Fragment>;
        }

        const isRevealed = !!revealedIndices[idx];

        if (isRevealed) {
          return (
            <button
              key={idx}
              type="button"
              onClick={() => toggleWord(idx)}
              className="inline-block mx-0.5 px-1.5 py-0.5 rounded bg-rose-500/10 text-rose-300 font-mono text-xs border border-rose-500/25 hover:bg-rose-500/20 transition-all cursor-pointer"
              title="Click to conceal profanity"
            >
              {seg.text}
            </button>
          );
        }

        return (
          <button
            key={idx}
            type="button"
            onClick={() => toggleWord(idx)}
            className="inline-block mx-0.5 px-2 py-0.5 rounded bg-white/[0.08] text-slate-400 font-mono text-xs border border-white/[0.12] hover:border-white/[0.25] hover:text-slate-200 hover:bg-white/[0.12] transition-all cursor-pointer select-none"
            title="Click to reveal masked profanity"
          >
            {'•'.repeat(Math.max(seg.text.length, 4))}
          </button>
        );
      })}
    </span>
  );
};
