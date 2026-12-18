import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { ImagePlus, RefreshCw, Upload } from 'lucide-react';
import { TubesBackground } from '@/components/ui/neon-flow';
import { ShaderAnimation } from '@/components/ui/shader-animation';
import { analyzeImageFile, askQuestion, resolveApiUrl } from './api/vqaClient';
import ComposerBox from './components/ComposerBox';
import type { AnalyzeResponse } from './types/vqa';

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
}

interface SessionState {
  id: string;
  analysis: AnalyzeResponse;
  messages: ChatMessage[];
}

const STARTER_SUGGESTIONS = [
  'What is happening in this image?',
  'How many people are there?',
  'Where is this image taken?',
  'What colors stand out?',
];

const SMOOTH_EASE = [0.16, 1, 0.3, 1] as const;

export default function App() {
  // Single-pass opening shader (2100ms); never repeats
  const [showShaderIntro, setShowShaderIntro] = useState(true);
  const [introOffsetY, setIntroOffsetY] = useState<number>(0);
  const [session, setSession] = useState<SessionState | null>(null);
  const [question, setQuestion] = useState('');
  const [analyzing, setAnalyzing] = useState(false);
  const [asking, setAsking] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState('');

  const uploadInputRef = useRef<HTMLInputElement>(null);
  const chatEndRef = useRef<HTMLDivElement>(null);
  const titleSlotRef = useRef<HTMLDivElement>(null);

  // Measure slot position before first paint so the single persistent title
  // starts centered on the landing shader and glides smoothly into place with zero blink.
  useLayoutEffect(() => {
    if (!showShaderIntro || session) return;

    const measure = () => {
      const slot = titleSlotRef.current;
      if (!slot) return;
      const rect = slot.getBoundingClientRect();
      const slotCenterY = rect.top + rect.height / 2;
      const viewportCenterY = window.innerHeight / 2;
      setIntroOffsetY(viewportCenterY - slotCenterY);
    };

    measure();
    window.addEventListener('resize', measure);
    return () => window.removeEventListener('resize', measure);
  }, [showShaderIntro, session]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [session?.messages?.length, asking, analyzing]);

  const handleAnalyzeFile = useCallback(async (file: File) => {
    if (!file || !file.type.startsWith('image/')) {
      setError('Please select a valid image file (PNG, JPG, WEBP).');
      return;
    }
    setShowShaderIntro(false);
    setError('');
    setAnalyzing(true);
    try {
      const analysis: AnalyzeResponse = await analyzeImageFile(file);
      setSession({
        id: analysis.session_id,
        analysis,
        messages: [],
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to analyze image.');
    } finally {
      setAnalyzing(false);
    }
  }, []);

  // Support Ctrl+V image paste
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const file = item.getAsFile();
          if (file) {
            handleAnalyzeFile(file);
            break;
          }
        }
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [handleAnalyzeFile]);

  const submitQuestion = useCallback(
    async (overrideText?: string) => {
      const q = (overrideText ?? question).trim();
      if (!session || !q || asking || analyzing) return;

      setError('');
      if (!overrideText) setQuestion('');

      const userMsg: ChatMessage = {
        id: `${Date.now()}-u`,
        role: 'user',
        text: q,
      };

      setSession((prev) =>
        prev ? { ...prev, messages: [...prev.messages, userMsg] } : prev
      );
      setAsking(true);

      try {
        const res = await askQuestion({
          sessionId: session.id,
          question: q,
          mode: 'auto',
        });
        const botMsg: ChatMessage = {
          id: `${Date.now()}-a`,
          role: 'assistant',
          text: res.answer,
        };
        setSession((prev) =>
          prev ? { ...prev, messages: [...prev.messages, botMsg] } : prev
        );
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to answer question.');
      } finally {
        setAsking(false);
      }
    },
    [session, question, asking, analyzing]
  );

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) handleAnalyzeFile(file);
  };

  const suggestedQuestions = session
    ? session.analysis.suggested_questions
    : STARTER_SUGGESTIONS;

  return (
    <div
      className="relative w-full h-screen overflow-hidden bg-[#050711] font-sans"
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
    >
      <input
        ref={uploadInputRef}
        type="file"
        accept="image/*"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleAnalyzeFile(f);
          e.target.value = '';
        }}
      />

      {/* Main Background: Interactive Neon Flow TubesBackground */}
      <TubesBackground className="h-screen w-full">
        <div className="h-full w-full flex flex-col overflow-hidden relative">
          {/* Opening Shader Backdrop (z-20): sits behind the persistent title (z-30) and fades smoothly */}
          <AnimatePresence>
            {showShaderIntro && (
              <motion.div
                key="shader-intro"
                initial={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.9, ease: SMOOTH_EASE }}
                className="fixed inset-0 z-20 bg-blue-700 cursor-pointer pointer-events-auto"
                onClick={() => setShowShaderIntro(false)}
                title="Click to continue"
              >
                <ShaderAnimation
                  durationMs={2100}
                  onComplete={() => setShowShaderIntro(false)}
                />
              </motion.div>
            )}
          </AnimatePresence>

          {/* Unified Scrollable Center Stage */}
          <div
            className={`flex-1 min-h-0 pointer-events-auto px-5 pt-6 pb-4 flex flex-col ${
              showShaderIntro ? 'overflow-visible' : 'overflow-y-auto overscroll-contain'
            }`}
          >
            <div className="w-full max-w-[720px] mx-auto flex flex-col gap-4 min-h-full">
              {session && (
                <motion.div
                  initial={{ opacity: 0, y: -8 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.35 }}
                  className="flex items-center justify-between gap-3 px-0.5 pb-1"
                >
                  <span className="font-gta-header text-2xl sm:text-3xl leading-none text-white select-none inline-block">
                    Visual Question Answering
                  </span>
                  <button
                    type="button"
                    disabled={analyzing}
                    onClick={(e) => {
                      e.stopPropagation();
                      uploadInputRef.current?.click();
                    }}
                    className="pointer-events-auto inline-flex items-center gap-1.5 h-7 px-3 rounded-full border border-white/15 bg-[#080b18]/35 backdrop-blur-md text-slate-200 text-xs font-medium cursor-pointer transition hover:bg-[#0c1022]/50 hover:border-blue-300/45 hover:text-white"
                  >
                    <RefreshCw size={12} />
                    <span>New image</span>
                  </button>
                </motion.div>
              )}

              {error && (
                <div
                  role="alert"
                  onClick={(e) => e.stopPropagation()}
                  className="pointer-events-auto px-3.5 py-2.5 rounded-2xl bg-red-950/55 backdrop-blur-md border border-red-400/40 text-red-200 text-xs flex items-center justify-between gap-2"
                >
                  <span>{error}</span>
                  <button
                    type="button"
                    onClick={() => setError('')}
                    className="text-red-200 font-semibold cursor-pointer"
                  >
                    Dismiss
                  </button>
                </div>
              )}

              {!session ? (
                <div className="flex-1 w-full flex flex-col items-center">
                  {/* Single persistent GTA title: starts dead-center over the shader (z-30) and glides smoothly above the upload box without ever unmounting */}
                  <div
                    ref={titleSlotRef}
                    className="flex-1 w-full flex items-center justify-center relative z-30 pointer-events-none"
                  >
                    <motion.div
                      initial={false}
                      animate={{
                        y: showShaderIntro ? introOffsetY : 0,
                        scale: showShaderIntro ? 1.72 : 1,
                      }}
                      transition={{
                        duration: 1.1,
                        ease: SMOOTH_EASE,
                      }}
                      style={{ willChange: 'transform', transformOrigin: 'center center' }}
                      className="font-gta-header w-full text-center flex flex-col items-center text-4xl sm:text-5xl leading-[0.94] text-white select-none"
                    >
                      <span>Visual Question</span>
                      <span>Answering</span>
                    </motion.div>
                  </div>

                  <motion.div
                    initial={{ opacity: 0, y: 20, scale: 0.97 }}
                    animate={
                      showShaderIntro
                        ? { opacity: 0, y: 20, scale: 0.97 }
                        : { opacity: 1, y: 0, scale: 1 }
                    }
                    transition={{
                      duration: 0.9,
                      delay: showShaderIntro ? 0 : 0.16,
                      ease: SMOOTH_EASE,
                    }}
                    role="button"
                    tabIndex={0}
                    onClick={(e) => {
                      e.stopPropagation();
                      uploadInputRef.current?.click();
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        uploadInputRef.current?.click();
                      }
                    }}
                    className={`shader-accent-box shrink-0 w-full py-10 px-6 flex flex-col items-center justify-center text-center cursor-pointer outline-none transition hover:bg-[#0c1022]/45 ${
                      showShaderIntro ? 'pointer-events-none' : 'pointer-events-auto'
                    } ${dragging ? 'bg-[#0c1022]/55' : ''}`}
                  >
                    <div className="w-11 h-11 rounded-xl bg-white/5 border border-white/15 text-white flex items-center justify-center mb-3">
                      {analyzing ? (
                        <ImagePlus size={20} className="spin" />
                      ) : (
                        <Upload size={20} />
                      )}
                    </div>
                    <div className="text-[15px] font-medium text-slate-50 mb-1">
                      {analyzing ? 'Analyzing image...' : 'Upload an image'}
                    </div>
                    <div className="text-xs text-slate-300/80">
                      Drop an image here, click to browse, or paste with Ctrl+V
                    </div>
                  </motion.div>

                  {/* Balanced bottom spacer so upload box sits cleanly centered */}
                  <div className="flex-1" />
                </div>
              ) : (
                <>
                  <div
                    onClick={(e) => e.stopPropagation()}
                    className="pointer-events-auto shader-accent-box shrink-0 overflow-hidden flex flex-col"
                  >
                    <div className="bg-black/35 flex items-center justify-center max-h-[340px] overflow-hidden">
                      <img
                        src={resolveApiUrl(session.analysis.image_url)}
                        alt={session.analysis.filename}
                        className="block max-w-full max-h-[340px] object-contain"
                      />
                    </div>
                    <div className="px-3.5 py-2.5 border-t border-white/10 flex items-center justify-between gap-3">
                      <div className="min-w-0 text-xs text-slate-200 truncate">
                        {session.analysis.caption || session.analysis.filename}
                      </div>
                      <button
                        type="button"
                        disabled={analyzing}
                        onClick={() => uploadInputRef.current?.click()}
                        className="inline-flex items-center gap-1.5 h-7 px-3 rounded-full border border-white/15 bg-white/5 text-slate-200 text-xs font-medium cursor-pointer transition hover:bg-white/15 hover:text-white"
                      >
                        <ImagePlus size={12} />
                        <span>Change</span>
                      </button>
                    </div>
                  </div>

                  <div className="flex flex-col gap-3 pb-1">
                    {session.messages.map((msg) => (
                      <div
                        key={msg.id}
                        className={
                          msg.role === 'user'
                            ? 'flex justify-end'
                            : 'flex justify-start'
                        }
                      >
                        <div
                          onClick={(e) => e.stopPropagation()}
                          className={
                            msg.role === 'user'
                              ? 'pointer-events-auto max-w-[82%] bg-blue-600/20 backdrop-blur-md border border-blue-300/30 rounded-2xl rounded-br-sm px-4 py-2.5 text-sm leading-relaxed text-white'
                              : 'pointer-events-auto max-w-[88%] bg-[#080b18]/45 backdrop-blur-md border border-white/15 rounded-2xl rounded-bl-sm px-4 py-3 text-sm leading-relaxed text-slate-100'
                          }
                        >
                          {msg.text}
                        </div>
                      </div>
                    ))}

                    {asking && (
                      <div className="flex justify-start">
                        <div className="pointer-events-auto bg-[#080b18]/45 backdrop-blur-md border border-white/15 rounded-2xl rounded-bl-sm px-4 py-2.5 text-xs text-slate-300">
                          Thinking...
                        </div>
                      </div>
                    )}

                    <div ref={chatEndRef} />
                  </div>
                </>
              )}
            </div>
          </div>

          {/* Bottom Dock: Suggested Questions + Shader-Bordered Translucent Chatbox */}
          <motion.div
            initial={{ opacity: 0, y: 22 }}
            animate={
              showShaderIntro
                ? { opacity: 0, y: 22 }
                : { opacity: 1, y: 0 }
            }
            transition={{
              duration: 0.9,
              delay: showShaderIntro ? 0 : 0.22,
              ease: SMOOTH_EASE,
            }}
            className={`shrink-0 px-5 pt-2 pb-3.5 relative z-10 ${
              showShaderIntro ? 'pointer-events-none' : ''
            }`}
          >
            {suggestedQuestions.length > 0 && (
              <div className="w-full max-w-[720px] mx-auto mb-2.5 flex flex-wrap gap-1.5">
                {suggestedQuestions.map((q) => (
                  <button
                    key={q}
                    type="button"
                    disabled={!session || asking || analyzing}
                    title={session ? `Ask: ${q}` : 'Upload an image first to ask'}
                    onClick={(e) => {
                      e.stopPropagation();
                      submitQuestion(q);
                    }}
                    className="pointer-events-auto border border-white/15 bg-[#080b18]/35 backdrop-blur-md text-slate-200 text-xs font-medium px-3 py-1.5 rounded-full cursor-pointer transition hover:bg-[#0c1022]/55 hover:border-fuchsia-400/50 hover:text-white disabled:opacity-45 disabled:cursor-not-allowed"
                  >
                    {q}
                  </button>
                ))}
              </div>
            )}

            <ComposerBox
              session={session}
              question={question}
              analyzing={analyzing}
              asking={asking}
              onChangeQuestion={setQuestion}
              onSubmit={() => submitQuestion()}
              onPickImageFile={handleAnalyzeFile}
            />

            <div className="mt-2 text-center text-[10px] uppercase tracking-widest text-white/45 animate-pulse pointer-events-none select-none">
              Move the cursor around to interact and Click background to randomize.
            </div>
          </motion.div>
        </div>
      </TubesBackground>
    </div>
  );
}
