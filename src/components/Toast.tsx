import { AlertCircle, CheckCircle2, X } from 'lucide-react';

export interface ToastNotice {
  id: string;
  kind: 'success' | 'error';
  message: string;
}

interface ToastStackProps {
  notices: ToastNotice[];
  onDismiss: (id: string) => void;
}

export function ToastStack({ notices, onDismiss }: ToastStackProps) {
  if (notices.length === 0) return null;

  return (
    <div
      className="fixed bottom-5 right-5 z-50 flex flex-col gap-2 max-w-sm w-[calc(100vw-2.5rem)]"
      role="status"
      aria-live="polite"
    >
      {notices.map((notice) => {
        const isSuccess = notice.kind === 'success';
        return (
          <div
            key={notice.id}
            className={`flex items-start gap-2.5 rounded-lg border px-4 py-3 text-sm shadow-sm bg-white ${
              isSuccess ? 'border-[#16865B]/30 text-[#172033]' : 'border-[#D94B55]/35 text-[#172033]'
            }`}
          >
            {isSuccess ? (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#16865B]" />
            ) : (
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#D94B55]" />
            )}
            <span className="flex-1 leading-snug">{notice.message}</span>
            <button
              type="button"
              onClick={() => onDismiss(notice.id)}
              className="text-[#64748B] hover:text-[#172033] transition-colors shrink-0 cursor-pointer"
              aria-label="Dismiss notification"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
