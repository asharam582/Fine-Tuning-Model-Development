import { useState, useEffect } from 'react';
import api from '../hooks/useApi';
import {
  Card, SectionHeader, CardHeader, Metric, StatusChip, Button,
  Alert, Grid, CodeBlock,
} from '../components/ui';

export default function Export() {
  const [ready, setReady] = useState(false);
  const [error, setError] = useState(null);

  const [adapterLoading, setAdapterLoading] = useState(false);
  const [adapterResult, setAdapterResult] = useState(null);
  const [mergeLoading, setMergeLoading] = useState(false);
  const [mergeResult, setMergeResult] = useState(null);

  useEffect(() => {
    api.systemInfo().then((info) => setReady(info.training_complete));
  }, []);

  async function handleSaveAdapter() {
    setError(null); setAdapterLoading(true);
    try { setAdapterResult(await api.exportAdapter()); }
    catch (e) { setError(e.message); }
    finally { setAdapterLoading(false); }
  }

  async function handleMerge() {
    setError(null); setMergeLoading(true);
    try { setMergeResult(await api.exportMerge()); }
    catch (e) { setError(e.message); }
    finally { setMergeLoading(false); }
  }

  if (!ready) {
    return (
      <div>
        <SectionHeader icon="💾" title="Export" />
        <Alert type="warning">Complete training first to export the model.</Alert>
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-xl)' }}>
      <SectionHeader
        icon="💾"
        title="Export & Save"
        subtitle="Save LoRA adapters or merge into the base model."
      />

      {error && <Alert type="error">{error}</Alert>}

      <Grid cols={2} gap="var(--space-lg)">
        {/* ADAPTER */}
        <Card delay={0}>
          <CardHeader icon="💾" title="LoRA Adapter" badge="~few MB" />
          <p style={{ fontSize: 13, color: 'var(--text-tertiary)', marginBottom: 'var(--space-lg)', lineHeight: 1.5 }}>
            Save only the trainable adapter weights. Tiny on disk, requires the base model to use.
          </p>

          <Button fullWidth loading={adapterLoading} onClick={handleSaveAdapter}>
            💾 Save Adapter
          </Button>

          {adapterResult && (
            <div style={{ marginTop: 'var(--space-lg)', animation: 'fadeInUp var(--duration-normal) var(--ease-out)' }}>
              <StatusChip status="success">Saved</StatusChip>
              <Grid cols={2} gap="var(--space-sm)">
                <Metric label="Path" value={adapterResult.path} mono={false} size="sm" />
                <Metric label="Size" value={`${adapterResult.size_mb} MB`} size="sm" />
              </Grid>
              <div style={{ marginTop: 'var(--space-md)' }}>
                <span style={{ fontSize: 11, fontWeight: 500, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                  Load code
                </span>
                <CodeBlock>{adapterResult.load_code}</CodeBlock>
              </div>
            </div>
          )}
        </Card>

        {/* MERGE */}
        <Card delay={80}>
          <CardHeader icon="🔗" title="Merged Model" badge="full size" />
          <p style={{ fontSize: 13, color: 'var(--text-tertiary)', marginBottom: 'var(--space-lg)', lineHeight: 1.5 }}>
            Fold the adapter into the base model. One standalone file, no PEFT needed at inference.
          </p>

          <Button fullWidth loading={mergeLoading} onClick={handleMerge}>
            🔗 Merge & Save
          </Button>

          {mergeResult && (
            <div style={{ marginTop: 'var(--space-lg)', animation: 'fadeInUp var(--duration-normal) var(--ease-out)' }}>
              <StatusChip status="success">Merged & saved</StatusChip>
              <Grid cols={2} gap="var(--space-sm)">
                <Metric label="Path" value={mergeResult.path} mono={false} size="sm" />
                <Metric label="Size" value={`${mergeResult.size_mb} MB`} size="sm" />
              </Grid>
              <div style={{ marginTop: 'var(--space-md)' }}>
                <span style={{ fontSize: 11, fontWeight: 500, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                  Load code
                </span>
                <CodeBlock>{mergeResult.load_code}</CodeBlock>
              </div>
            </div>
          )}
        </Card>
      </Grid>

      {/* Comparison */}
      <Card delay={160}>
        <CardHeader icon="⚖️" title="Adapter vs Merged" />
        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 14, fontVariantNumeric: 'tabular-nums' }}>
            <thead>
              <tr>
                {['Feature', 'LoRA Adapter', 'Merged Model'].map((h) => (
                  <th key={h} style={{
                    textAlign: 'left', padding: '10px 14px',
                    borderBottom: '1px solid var(--border-subtle)',
                    color: 'var(--text-muted)', fontWeight: 500, fontSize: 11,
                    textTransform: 'uppercase', letterSpacing: '0.06em',
                  }}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {[
                ['File size', '~few MB', '~full base model'],
                ['Inference', 'Slightly slower', 'Native speed'],
                ['Flexibility', 'Swap adapters per task', 'Single model'],
                ['Best for', 'Development', 'Production'],
              ].map(([feat, adapter, merged], i) => (
                <tr key={feat} style={{ animation: `fadeIn var(--duration-normal) var(--ease-out) ${i * 60}ms backwards` }}>
                  <td style={{ padding: '12px 14px', borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-primary)', fontWeight: 500 }}>
                    {feat}
                  </td>
                  <td style={{ padding: '12px 14px', borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-secondary)' }}>
                    {adapter}
                  </td>
                  <td style={{ padding: '12px 14px', borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-secondary)' }}>
                    {merged}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
