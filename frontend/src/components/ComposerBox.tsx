import React, { useRef } from 'react';
import { ArrowUp, Loader2, Plus } from 'lucide-react';
import { resolveApiUrl } from '../api/vqaClient';
import type { AnalyzeResponse } from '../types/vqa';

interface ComposerBoxProps {
  session: { id: string; analysis: AnalyzeResponse } | null;
  question: string;
  analyzing: boolean;
  asking: boolean;
  onChangeQuestion: (value: string) => void;
  onSubmit: () => void;
  onPickImageFile: (file: File) => void;
}

export default function ComposerBox({
  session,
  question,
  analyzing,
  asking,
  onChangeQuestion,
  onSubmit,
  onPickImageFile,
}: ComposerBoxProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (session && question.trim() && !asking && !analyzing) {
        onSubmit();
      }
    }
  };

  const handleInput = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    onChangeQuestion(e.target.value);
    const el = textareaRef.current;
    if (el) {
      el.style.height = 'auto';
      el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
    }
  };

  const canSend = Boolean(session && question.trim() && !asking && !analyzing);

  return (
    <div
      className="w-full max-w-[720px] mx-auto pointer-events-auto"
      onClick={(e) => e.stopPropagation()}
    >
      <div className="shader-accent-box px-3.5 pt-3 pb-2.5 transition-colors focus-within:bg-[#0c1022]/45 focus-within:border-blue-300/35">
        <textarea
          ref={textareaRef}
          rows={1}
          className="w-full border-none outline-none resize-none bg-transparent text-slate-50 placeholder:text-slate-400/80 text-sm leading-relaxed min-h-[24px] max-h-[140px] px-0.5 pb-1.5"
          value={question}
          onChange={handleInput}
          onKeyDown={handleKeyDown}
          disabled={analyzing}
          placeholder={
            analyzing
              ? 'Analyzing image...'
              : session
                ? 'Ask anything about this image...'
                : 'Upload an image above to ask questions...'
          }
        />

        <div className="flex items-center justify-between gap-2.5 pt-0.5">
          <div className="flex items-center gap-2">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onPickImageFile(f);
                e.target.value = '';
              }}
            />

            <button
              type="button"
              className="w-8 h-8 rounded-full border border-white/15 bg-white/5 text-slate-300 inline-flex items-center justify-center cursor-pointer transition hover:bg-fuchsia-500/20 hover:border-fuchsia-400/50 hover:text-white disabled:opacity-45 disabled:cursor-not-allowed"
              disabled={analyzing}
              onClick={() => fileInputRef.current?.click()}
              title={session ? 'Upload another image' : 'Upload image'}
              aria-label="Upload image"
            >
              {analyzing ? <Loader2 size={16} className="spin" /> : <Plus size={16} />}
            </button>

            {session && (
              <div
                className="inline-flex items-center gap-1.5 h-7 pl-1.5 pr-2.5 rounded-full border border-white/15 bg-white/5 text-slate-200 text-xs max-w-[240px]"
                title={session.analysis.filename}
              >
                <img
                  src={resolveApiUrl(session.analysis.image_url)}
                  alt={session.analysis.filename}
                  className="w-4.5 h-4.5 rounded-full object-cover"
                />
                <span className="truncate">{session.analysis.filename}</span>
              </div>
            )}
          </div>

          <button
            type="button"
            className="w-8 h-8 rounded-full border-none bg-white text-slate-950 inline-flex items-center justify-center cursor-pointer shadow-[0_4px_16px_rgba(96,174,213,0.4)] transition hover:bg-sky-50 hover:scale-105 disabled:bg-white/15 disabled:text-white/35 disabled:shadow-none disabled:cursor-not-allowed disabled:hover:scale-100"
            disabled={!canSend}
            onClick={onSubmit}
            aria-label="Send question"
          >
            {asking ? <Loader2 size={15} className="spin" /> : <ArrowUp size={16} />}
          </button>
        </div>
      </div>
    </div>
  );
}
