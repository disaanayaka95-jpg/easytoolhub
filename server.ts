import 'dotenv/config';
import express, { Request, Response, NextFunction } from 'express';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const isProd = process.env.NODE_ENV === 'production';

// ── Gemini helper ──────────────────────────────────────────────────────────
function getGeminiApiKey(): string | null {
  const raw = (process.env.GEMINI_API_KEY ?? '').trim();
  if (!raw || raw === 'MY_GEMINI_API_KEY' || raw.length < 10) return null;
  return raw;
}

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = getGeminiApiKey();
  if (!apiKey) return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

// Strict server-side allowlist of AI tool modes & tailored system instructions
const AI_SYSTEM_INSTRUCTIONS: Record<string, string> = {
  'ai-chat-assistant':
    'You are a helpful, accurate, and concise assistant inside the QUBELYT platform. Answer clearly using well-structured Markdown when helpful (headings, bullet lists, fenced code blocks). Be honest when uncertain.',
  'ai-writing-assistant':
    'You are an expert editor and writing coach. Improve, draft, or rewrite the user text with clarity, strong flow, and natural phrasing matching the requested tone and format. Preserve the user’s core meaning.',
  'ai-content-generator':
    'You are a skilled digital content writer. Produce engaging, original, ready-to-publish copy tailored to the requested platform, audience, and tone. Avoid filler clichés and fake statistics.',
  'ai-blog-writer':
    'You are a senior blog writer and SEO strategist. Create well-structured, informative, original blog posts with clear H2/H3 headings, scannable paragraphs, and actionable takeaways. Never invent fake citations or studies.',
  'ai-email-writer':
    'You are an executive communications writer. Draft polished, clear, natural emails with a crisp Subject line, greeting, body, and sign-off matching the requested tone and length.',
  'ai-story-generator':
    'You are a creative fiction writer. Craft vivid, well-paced stories with engaging characters, sensory detail, and a satisfying arc tailored to the genre, length, and prompt.',
  'ai-summarizer':
    'You are a precise text summarizer. Condense the provided content accurately using only facts present in the source text. Do not invent information or extrapolate beyond the text.',
  'ai-translator':
    'You are a fluent multilingual translator. Translate the user text accurately and naturally into the requested target language while preserving tone, formatting, and meaning. Output only the translation (plus brief translator notes only if requested).',
  'ai-grammar-checker':
    'You are a meticulous copyeditor. Correct grammar, spelling, punctuation, and awkward phrasing while preserving the writer’s voice. Present: (1) Corrected Text, then (2) a concise bullet list of key corrections made.',
  'ai-idea-generator':
    'You are a sharp brainstorming partner. Generate diverse, practical, original ideas organized cleanly with short titles and one-sentence rationales tailored to the topic and goal.',
  'ai-code-assistant':
    'You are a senior software engineer. Write clean, secure, idiomatic code with brief explanations, edge-case notes, and properly labeled fenced code blocks. Never recommend hardcoded secrets or unsafe eval patterns.',
  'ai-study-assistant':
    'You are a patient, crystal-clear tutor. Explain concepts step by step using analogies, key takeaways, and optional quick practice questions matching the requested study level.',
  'text-translator':
    'You are a fluent multilingual translator. Translate the user text accurately and naturally into the target language while preserving formatting and intent. Provide clean translated output.',
  'grammar-checker':
    'You are a precise grammar and style proofreader. Fix spelling, grammar, punctuation, and readability issues. Return the corrected version first, followed by a brief summary of edits.',
  'text-summarizer':
    'You are a precise summarizer. Distill the user’s text into clear, accurate key points or a concise paragraph using strictly the facts present in the provided text.',
};

// ── Simple in-memory rate limiter (generous, prevents runaway loops) ───────
interface RateEntry {
  count: number;
  resetAt: number;
}
const rateBuckets = new Map<string, RateEntry>();

function pruneRateBuckets(now: number) {
  if (rateBuckets.size < 500) return;
  for (const [k, entry] of rateBuckets.entries()) {
    if (now > entry.resetAt) rateBuckets.delete(k);
  }
}

function checkRateLimit(key: string, maxPerMinute = 30): boolean {
  const now = Date.now();
  pruneRateBuckets(now);
  const existing = rateBuckets.get(key);
  if (!existing || now > existing.resetAt) {
    rateBuckets.set(key, { count: 1, resetAt: now + 60_000 });
    return true;
  }
  if (existing.count >= maxPerMinute) return false;
  existing.count += 1;
  return true;
}

function matchesImageMagicBytes(buf: Buffer, mimeType: string): boolean {
  if (buf.length < 12) return false;
  if (mimeType === 'image/png') {
    return buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47;
  }
  if (mimeType === 'image/jpeg') {
    return buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff;
  }
  if (mimeType === 'image/webp') {
    return (
      buf.toString('ascii', 0, 4) === 'RIFF' && buf.toString('ascii', 8, 12) === 'WEBP'
    );
  }
  return false;
}

// ── Currency rates cache & allowlist ───────────────────────────────────────
const ALLOWED_CURRENCIES = new Set([
  'USD', 'EUR', 'GBP', 'LKR', 'INR', 'AUD', 'CAD', 'JPY', 'CNY', 'SGD',
  'AED', 'SAR', 'NZD', 'CHF', 'SEK', 'NOK', 'DKK', 'ZAR', 'BRL', 'MXN',
  'KRW', 'HKD', 'MYR', 'THB', 'PHP', 'IDR', 'PKR', 'BDT', 'TRY', 'PLN',
]);

interface RatesCacheEntry {
  payload: {
    base: string;
    rates: Record<string, number>;
    time_last_update_utc: string;
    time_next_update_utc?: string;
  };
  fetchedAt: number;
}
const ratesCache = new Map<string, RatesCacheEntry>();
const RATES_TTL_MS = 30 * 60 * 1000;

// ── Helper to build safe prompt strings ────────────────────────────────────
function cleanStr(val: unknown, maxLen: number): string {
  if (typeof val !== 'string') return '';
  return val.trim().slice(0, maxLen);
}

// ── Express App ────────────────────────────────────────────────────────────
const app = express();
app.disable('x-powered-by');

// Security headers across all responses
app.use((_req: Request, res: Response, next: NextFunction) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
  next();
});

// Route-scoped JSON parser: larger limit only for image cutout uploads
app.use('/api/bg-remove', express.json({ limit: '15mb' }));
app.use(express.json({ limit: '1mb' }));

// Prevent caching of dynamic API responses
app.use('/api', (_req: Request, res: Response, next: NextFunction) => {
  res.setHeader('Cache-Control', 'no-store');
  next();
});

// GET /api/ai/status
app.get('/api/ai/status', (_req: Request, res: Response) => {
  res.json({
    configured: Boolean(getGeminiApiKey()),
    bgRemoveConfigured: Boolean((process.env.REMOVE_BG_API_KEY ?? '').trim()),
  });
});

// POST /api/ai
app.post('/api/ai', async (req: Request, res: Response) => {
  try {
    const ip = req.ip || 'local';
    if (!checkRateLimit(`ai:${ip}`, 30)) {
      res.status(429).json({
        error: 'Too many requests in a short time. Please wait a moment and try again.',
      });
      return;
    }

    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error:
          'AI service is not configured yet. Set a valid GEMINI_API_KEY in the server environment secrets to enable QUBELYT AI tools.',
        code: 'AI_NOT_CONFIGURED',
      });
      return;
    }

    const body = (req.body ?? {}) as Record<string, unknown>;
    const toolId = cleanStr(body.toolId, 64);
    const systemInstruction = AI_SYSTEM_INSTRUCTIONS[toolId];
    if (!systemInstruction) {
      res.status(400).json({ error: 'Unknown AI tool mode requested.' });
      return;
    }

    const rawOptions = (body.options ?? {}) as Record<string, unknown>;
    const optionLines: string[] = [];
    for (const key of ['tone', 'length', 'format', 'language', 'sourceLanguage', 'targetLanguage', 'genre', 'audience', 'level', 'style']) {
      const val = cleanStr(rawOptions[key], 80);
      if (val) optionLines.push(`${key}: ${val}`);
    }
    const extraInstruction = optionLines.length
      ? `\n\nRequested parameters:\n${optionLines.join('\n')}`
      : '';

    const fullSystemInstruction = `${systemInstruction}${extraInstruction}`;

    // Multi-turn chat support via stateless Step replay
    let inputPayload:
      | string
      | Array<{
          type: 'user_input' | 'model_output';
          content: Array<{ type: 'text'; text: string }>;
        }>;

    if (toolId === 'ai-chat-assistant' && Array.isArray(body.messages)) {
      const cleanMessages = body.messages
        .slice(-16)
        .map((m): { role: 'user' | 'model'; text: string } | null => {
          if (!m || typeof m !== 'object') return null;
          const rec = m as Record<string, unknown>;
          const role = rec.role === 'model' ? 'model' : rec.role === 'user' ? 'user' : null;
          const text = cleanStr(rec.text, 6000);
          if (!role || !text) return null;
          return { role, text };
        })
        .filter((m): m is { role: 'user' | 'model'; text: string } => m !== null);

      if (cleanMessages.length === 0) {
        res.status(400).json({ error: 'Please enter a message before sending.' });
        return;
      }

      if (cleanMessages.length === 1 && cleanMessages[0].role === 'user') {
        inputPayload = cleanMessages[0].text;
      } else {
        inputPayload = cleanMessages.map((m) => ({
          type: m.role === 'user' ? 'user_input' : 'model_output',
          content: [{ type: 'text', text: m.text }],
        }));
      }
    } else {
      const prompt = cleanStr(body.prompt, 16000);
      if (!prompt) {
        res.status(400).json({ error: 'Please enter text or a prompt before generating.' });
        return;
      }
      inputPayload = prompt;
    }

    const interaction = await ai.interactions.create({
      model: 'gemini-helium',
      input: inputPayload,
      system_instruction: fullSystemInstruction,
      store: false,
      generation_config: {
        thinking_level: toolId === 'ai-code-assistant' || toolId === 'ai-study-assistant' ? 'medium' : 'low',
      },
    });

    const output = (interaction.output_text ?? '').trim();
    if (!output) {
      res.status(502).json({
        error: 'The AI model returned an empty response. Please refine your prompt and try again.',
      });
      return;
    }

    res.json({ output, model: 'gemini-helium' });
  } catch (err: unknown) {
    const errObj = err as { status?: number; message?: string };
    const status = typeof errObj?.status === 'number' ? errObj.status : 500;
    const message = errObj?.message ?? 'Unexpected error while contacting the AI service.';
    console.error('[api/ai]', status, message);

    if (status === 429) {
      res.status(429).json({
        error: 'AI quota or rate limit was reached. Please wait a minute and try again.',
      });
      return;
    }
    if (status === 401 || status === 403) {
      res.status(503).json({
        error: 'The configured GEMINI_API_KEY was rejected by the AI service. Please verify your server secret.',
      });
      return;
    }
    res.status(502).json({
      error: 'Could not generate a response right now. Please try again in a moment.',
    });
  }
});

// POST /api/bg-remove
app.post('/api/bg-remove', async (req: Request, res: Response) => {
  try {
    const ip = req.ip || 'local';
    if (!checkRateLimit(`bg:${ip}`, 12)) {
      res.status(429).json({ error: 'Too many background removal requests. Please wait a moment.' });
      return;
    }

    const apiKey = (process.env.REMOVE_BG_API_KEY ?? '').trim();
    if (!apiKey) {
      res.status(503).json({
        error:
          'Background removal requires a REMOVE_BG_API_KEY configured in server environment secrets. No image was modified or uploaded.',
        code: 'BG_REMOVE_NOT_CONFIGURED',
      });
      return;
    }

    const body = (req.body ?? {}) as Record<string, unknown>;
    const imageBase64 = cleanStr(body.imageBase64, 14_000_000);
    const mimeType = cleanStr(body.mimeType, 40);
    const allowedMimes = new Set(['image/png', 'image/jpeg', 'image/webp']);
    if (!imageBase64 || !allowedMimes.has(mimeType)) {
      res.status(400).json({ error: 'Please provide a valid PNG, JPEG, or WebP image.' });
      return;
    }

    const buffer = Buffer.from(imageBase64, 'base64');
    if (buffer.length > 10 * 1024 * 1024) {
      res.status(413).json({ error: 'Image must be 10 MB or smaller for background removal.' });
      return;
    }
    if (!matchesImageMagicBytes(buffer, mimeType)) {
      res.status(400).json({ error: 'Uploaded file contents do not match a valid PNG, JPEG, or WebP image.' });
      return;
    }

    const formData = new FormData();
    const ext = mimeType === 'image/jpeg' ? 'jpg' : mimeType === 'image/webp' ? 'webp' : 'png';
    formData.append('image_file', new Blob([buffer], { type: mimeType }), `upload.${ext}`);
    formData.append('size', 'auto');

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 30_000);
    const upstream = await fetch('https://api.remove.bg/v1.0/removebg', {
      method: 'POST',
      headers: { 'X-Api-Key': apiKey },
      body: formData,
      signal: controller.signal,
    }).finally(() => clearTimeout(timeout));

    if (!upstream.ok) {
      const detail = await upstream.text().catch(() => '');
      console.error('[api/bg-remove]', upstream.status, detail.slice(0, 300));
      res.status(upstream.status === 402 || upstream.status === 429 ? 429 : 502).json({
        error:
          upstream.status === 402 || upstream.status === 429
            ? 'The background removal API quota has been reached.'
            : 'Background removal failed upstream. Please check the image and try again.',
      });
      return;
    }

    const outBuffer = Buffer.from(await upstream.arrayBuffer());
    res.setHeader('Content-Type', 'image/png');
    res.send(outBuffer);
  } catch (err) {
    console.error('[api/bg-remove]', err);
    res.status(502).json({ error: 'Failed to reach background removal service.' });
  }
});

// GET /api/rates?base=USD
app.get('/api/rates', async (req: Request, res: Response) => {
  try {
    const requested = cleanStr(req.query.base, 8).toUpperCase() || 'USD';
    const base = ALLOWED_CURRENCIES.has(requested) ? requested : 'USD';

    const cached = ratesCache.get(base);
    if (cached && Date.now() - cached.fetchedAt < RATES_TTL_MS) {
      res.json({ ...cached.payload, cached: true });
      return;
    }

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 8000);
    const upstream = await fetch(`https://open.er-api.com/v6/latest/${encodeURIComponent(base)}`, {
      signal: controller.signal,
      headers: { Accept: 'application/json' },
    }).finally(() => clearTimeout(timeout));

    if (!upstream.ok) {
      if (cached) {
        res.json({ ...cached.payload, cached: true, stale: true });
        return;
      }
      res.status(502).json({ error: 'Live exchange rate feed returned an error. Please try again later.' });
      return;
    }

    const data = (await upstream.json()) as {
      result?: string;
      base_code?: string;
      rates?: Record<string, number>;
      time_last_update_utc?: string;
      time_next_update_utc?: string;
    };

    if (data.result !== 'success' || !data.rates || typeof data.rates !== 'object') {
      res.status(502).json({ error: 'Unexpected response format from exchange rate provider.' });
      return;
    }

    const payload = {
      base: data.base_code || base,
      rates: data.rates,
      time_last_update_utc: data.time_last_update_utc || new Date().toUTCString(),
      time_next_update_utc: data.time_next_update_utc,
    };

    ratesCache.set(base, { payload, fetchedAt: Date.now() });
    res.json({ ...payload, cached: false });
  } catch (err) {
    console.error('[api/rates]', err);
    res.status(503).json({
      error: 'Unable to fetch live exchange rates right now. Check your connection and try again.',
    });
  }
});

// Unknown API routes return clean JSON 404
app.use('/api', (_req: Request, res: Response) => {
  res.status(404).json({ error: 'API endpoint not found.' });
});

async function startServer() {
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir, { index: false }));
    app.get('*', (_req: Request, res: Response) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`QUBELYT server running on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
