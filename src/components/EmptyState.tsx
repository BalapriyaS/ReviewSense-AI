import type { ReactNode } from 'react';
import { ArrowRight } from 'lucide-react';

interface EmptyStateProps {
  icon: ReactNode;
  title: string;
  description: string;
  actionLabel?: string;
  onAction?: () => void;
  secondaryAction?: ReactNode;
}

export function EmptyState({
  icon,
  title,
  description,
  actionLabel,
  onAction,
  secondaryAction,
}: EmptyStateProps) {
  return (
    <div className="bg-white border border-[#E5EAF1] rounded-lg px-6 py-14 text-center">
      <div className="mx-auto mb-4 flex h-11 w-11 items-center justify-center rounded-lg bg-[#F1F5F9] text-[#64748B]">
        {icon}
      </div>
      <h3 className="text-base font-semibold text-[#172033]">{title}</h3>
      <p className="mx-auto mt-2 max-w-md text-sm leading-relaxed text-[#64748B]">{description}</p>
      {(actionLabel || secondaryAction) && (
        <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
          {actionLabel && onAction && (
            <button
              type="button"
              onClick={onAction}
              className="inline-flex items-center gap-2 rounded-md bg-[#3659C9] px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-[#2B49AA] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3659C9] whitespace-nowrap shrink-0 cursor-pointer"
            >
              <span>{actionLabel}</span>
              <ArrowRight className="h-4 w-4" />
            </button>
          )}
          {secondaryAction}
        </div>
      )}
    </div>
  );
}
