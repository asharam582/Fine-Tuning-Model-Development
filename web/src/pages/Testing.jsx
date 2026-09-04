import { useState, useEffect } from 'react';
import api from '../hooks/useApi';
import {
  Card, SectionHeader, CardHeader, Button, Slider, Alert, Grid, Textarea, Spinner,
} from '../components/ui';

export default function Testing() {
  const [ready, setReady] = useState(false);
  const [prompt, setPrompt] = useState('This movie was absolutely');
  const [maxTokens, setMaxTokens] = useState(100);
  const [temperature, setTemperature] = useState(0.7);
  const [topP, setTopP] = useState(0.9);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const [quickResults, setQuickResults] = useState([]);
  const [quickLoading, setQuickLoading] = useState(false);

  const quickPrompts = [
    'This movie was absolutely',
    'I really enjoyed',
    'The plot was',
    'The acting performance',
  ];

  useEffect(() => {
    api.systemInfo().then((info) => setReady(info.training_complete));
  }, []);

  async function handleGenerate() {
    setError(null); setLoading(true); setResult(null);
    try {
      const res = await api.generate({ prompt, max_new_tokens: maxTokens, temperature, top_p: topP });
      setResult(res);
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }

  async function handleQuickTests() {
    setQuickLoading(true); setQuickResults([]);
    const results = [];
    for (const p of quickPrompts) {
      try {
        const res = await api.generate({ prompt: p, max_new_tokens: 50, temperature: 0.7, top_p: 0.9 });
        results.push({ prompt: p, result: res, error: null });
      } catch (e) { results.push({ prompt: p, result: null, error: e.message }); }
      setQuickResults([...results]); // Show results as they come in
    }
    setQuickLoading(false);
  }

  if (!ready) {
    return (
      <div>
        <SectionHeader icon="🧪" title="Testing" />
        <Alert type="warning">Complete training first to test the fine-tuned model.</Alert>
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-xl)' }}>
      <SectionHeader
        icon="🧪"
        title="Model Testing"
        subtitle="Generate text with your LoRA-tuned model."
      />

      {error && <Alert type="error">{error}</Alert>}

      {/* Generation params */}
      <Card delay={0}>
        <CardHeader icon="⚙️" title="Generation Parameters" />
        <Grid cols={3} gap="var(--space-lg)">
          <Slider label="Max tokens" value={maxTokens} min={20} max={200} step={10}
            onChange={(e) => setMaxTokens(+e.target.value)} />
          <Slider label="Temperature" value={temperature} min={0.1} max={2.0} step={0.1}
            onChange={(e) => setTemperature(+e.target.value)} />
          <Slider label="Top P" value={topP} min={0.1} max={1.0} step={0.05}
            onChange={(e) => setTopP(+e.target.value)} />
        </Grid>
      </Card>

      {/* Free-form generation */}
      <Card delay={80}>
        <CardHeader icon="💬" title="Generate Text" />

        <Textarea
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          rows={3}
          placeholder="Enter your prompt..."
        />

        <div style={{ marginTop: 'var(--space-md)' }}>
          <Button loading={loading} onClick={handleGenerate} disabled={!prompt.trim()}>
            🎯 Generate
          </Button>
        </div>

        {result && (
          <div style={{ marginTop: 'var(--space-xl)' }}>
            {/* Full result */}
            <div style={{
              padding: 'var(--space-md) var(--space-lg)',
              background: 'var(--success-bg)',
              border: '1px solid rgba(45,212,160,0.15)',
              borderRadius: 'var(--radius-md)',
              fontSize: 15,
              lineHeight: 1.7,
              color: 'var(--text-primary)',
              animation: 'fadeInUp var(--duration-normal) var(--ease-out)',
            }}>
              <span style={{ color: 'var(--text-muted)' }}>{result.prompt}</span>
              <span style={{ color: 'var(--accent-amber)' }}>{result.generated}</span>
            </div>

            {/* Generated part */}
            <div style={{ marginTop: 'var(--space-md)' }}>
              <span style={{ fontSize: 12, fontWeight: 500, color: 'var(--text-tertiary)', letterSpacing: '0.04em', textTransform: 'uppercase' }}>
                Generated
              </span>
              <pre style={{
                marginTop: 6, padding: 'var(--space-md)',
                background: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)',
                borderRadius: 'var(--radius-sm)', fontSize: 13, fontFamily: 'var(--font-mono)',
                color: 'var(--text-secondary)', whiteSpace: 'pre-wrap', wordBreak: 'break-word',
              }}>
                {result.generated}
              </pre>
            </div>
          </div>
        )}
      </Card>

      {/* Quick tests */}
      <Card delay={160}>
        <CardHeader icon="🎲" title="Quick Tests" badge={`${quickPrompts.length} prompts`} />

        <Button fullWidth loading={quickLoading} onClick={handleQuickTests} variant={quickResults.length ? 'ghost' : 'primary'}>
          ✨ Generate quick examples
        </Button>

        {quickResults.length > 0 && (
          <div style={{ marginTop: 'var(--space-lg)', display: 'flex', flexDirection: 'column', gap: 'var(--space-sm)' }}>
            {quickResults.map((qr, i) => (
              <div
                key={i}
                style={{
                  padding: 'var(--space-md)',
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: 'var(--radius-sm)',
                  animation: `fadeInUp var(--duration-normal) var(--ease-out) ${i * 80}ms backwards`,
                }}
              >
                <div style={{ fontSize: 12, fontWeight: 500, color: 'var(--accent-coral)', marginBottom: 6, fontFamily: 'var(--font-mono)' }}>
                  &ldquo;{qr.prompt}&rdquo;
                </div>
                {qr.error ? (
                  <div style={{ color: 'var(--error)', fontSize: 13 }}>{qr.error}</div>
                ) : (
                  <div style={{ fontSize: 14, color: 'var(--text-secondary)', lineHeight: 1.6 }}>
                    <span style={{ color: 'var(--text-muted)' }}>{qr.prompt}</span>
                    <span style={{ color: 'var(--text-primary)' }}>{qr.result.generated}</span>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </Card>
    </div>
  );
}
