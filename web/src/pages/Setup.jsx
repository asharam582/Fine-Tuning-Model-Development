import { useState, useEffect } from 'react';
import api from '../hooks/useApi';
import {
  Card, SectionHeader, CardHeader, Metric, StatusChip, Button,
  Select, Slider, Input, Alert, Grid, ToggleGroup, Divider,
} from '../components/ui';

export default function Setup() {
  const [modelPresets, setModelPresets] = useState([]);
  const [modelId, setModelId] = useState('');
  const [modelCustom, setModelCustom] = useState('');
  const [modelMode, setModelMode] = useState('Preset');
  const [modelLoading, setModelLoading] = useState(false);
  const [modelResult, setModelResult] = useState(null);

  const [datasetPresets, setDatasetPresets] = useState([]);
  const [datasetName, setDatasetName] = useState('');
  const [datasetCustom, setDatasetCustom] = useState('');
  const [datasetMode, setDatasetMode] = useState('Preset');
  const [numSamples, setNumSamples] = useState(1000);
  const [maxLength, setMaxLength] = useState(512);
  const [textColumn, setTextColumn] = useState('text');
  const [datasetLoading, setDatasetLoading] = useState(false);
  const [datasetResult, setDatasetResult] = useState(null);

  const [loraR, setLoraR] = useState(16);
  const [loraAlpha, setLoraAlpha] = useState(32);
  const [loraDropout, setLoraDropout] = useState(0.05);
  const [loraLoading, setLoraLoading] = useState(false);
  const [loraResult, setLoraResult] = useState(null);

  const [error, setError] = useState(null);

  useEffect(() => {
    Promise.all([api.modelPresets(), api.datasetPresets()])
      .then(([m, d]) => {
        setModelPresets(m.presets);
        setModelId(m.presets[0] || '');
        setDatasetPresets(d.presets);
        setDatasetName(d.presets[0] || '');
        setNumSamples(d.defaults.num_samples);
        setMaxLength(d.defaults.max_length);
        setTextColumn(d.defaults.text_column);
      })
      .catch((e) => setError(e.message));
  }, []);

  const effectiveModelId = modelMode === 'Preset' ? modelId : modelCustom;
  const effectiveDatasetName = datasetMode === 'Preset' ? datasetName : datasetCustom;

  async function handleLoadModel() {
    setError(null);
    setModelLoading(true);
    try {
      const res = await api.loadModel(effectiveModelId);
      setModelResult(res);
    } catch (e) { setError(e.message); }
    finally { setModelLoading(false); }
  }

  async function handleLoadDataset() {
    if (!modelResult) { setError('Load a model first'); return; }
    setError(null);
    setDatasetLoading(true);
    try {
      const res = await api.loadDataset({
        dataset_name: effectiveDatasetName,
        num_samples: numSamples,
        max_length: maxLength,
        text_column: textColumn,
      });
      setDatasetResult(res);
    } catch (e) { setError(e.message); }
    finally { setDatasetLoading(false); }
  }

  async function handleApplyLora() {
    setError(null);
    setLoraLoading(true);
    try {
      const res = await api.applyLora({ r: loraR, alpha: loraAlpha, dropout: loraDropout });
      setLoraResult(res);
    } catch (e) { setError(e.message); }
    finally { setLoraLoading(false); }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-xl)' }}>
      <SectionHeader
        icon="⚙️"
        title="Setup & Preparation"
        subtitle="Load your model, prepare a dataset, and configure LoRA adapters."
      />

      {error && <Alert type="error">{error}</Alert>}

      <Grid cols={2} gap="var(--space-lg)">
        {/* MODEL */}
        <Card delay={0}>
          <CardHeader icon="🤖" title="Model" badge={modelResult ? 'loaded' : null} />

          <ToggleGroup
            options={['Preset', 'Custom']}
            value={modelMode}
            onChange={setModelMode}
          />

          <div style={{ marginTop: 'var(--space-md)' }}>
            {modelMode === 'Preset' ? (
              <Select label="Base model" options={modelPresets} value={modelId}
                onChange={(e) => setModelId(e.target.value)} />
            ) : (
              <Input label="HuggingFace model path" placeholder="username/model-name"
                value={modelCustom} onChange={(e) => setModelCustom(e.target.value)} />
            )}
          </div>

          <div style={{ marginTop: 'var(--space-lg)' }}>
            <Button fullWidth loading={modelLoading} disabled={!effectiveModelId} onClick={handleLoadModel}>
              Load Model & Tokenizer
            </Button>
          </div>

          {modelResult && (
            <div style={{ marginTop: 'var(--space-lg)' }}>
              <StatusChip status="success">Model loaded</StatusChip>
              <div style={{ marginTop: 'var(--space-sm)' }}>
                <Metric label="Total parameters" value={modelResult.total_params.toLocaleString()} />
              </div>
            </div>
          )}
        </Card>

        {/* DATASET */}
        <Card delay={80}>
          <CardHeader icon="📊" title="Dataset" badge={datasetResult ? 'loaded' : null} />

          <ToggleGroup
            options={['Preset', 'Custom']}
            value={datasetMode}
            onChange={setDatasetMode}
          />

          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-md)', marginTop: 'var(--space-md)' }}>
            {datasetMode === 'Preset' ? (
              <Select label="Dataset" options={datasetPresets} value={datasetName}
                onChange={(e) => setDatasetName(e.target.value)} />
            ) : (
              <Input label="HuggingFace dataset path" placeholder="namespace/dataset-name"
                value={datasetCustom} onChange={(e) => setDatasetCustom(e.target.value)} />
            )}
            <Input label="Text column" value={textColumn} onChange={(e) => setTextColumn(e.target.value)} />
            <Slider label="Samples" value={numSamples} min={100} max={10000} step={100}
              onChange={(e) => setNumSamples(+e.target.value)} />
            <Slider label="Max sequence length" value={maxLength} min={128} max={1024} step={128}
              onChange={(e) => setMaxLength(+e.target.value)} />
          </div>

          <div style={{ marginTop: 'var(--space-lg)' }}>
            <Button fullWidth loading={datasetLoading} disabled={!effectiveDatasetName || !modelResult}
              onClick={handleLoadDataset}>
              Load & Tokenize Dataset
            </Button>
          </div>

          {datasetResult && (
            <div style={{ marginTop: 'var(--space-lg)' }}>
              <StatusChip status="success">Dataset ready</StatusChip>
              <Grid cols={2} gap="var(--space-sm)">
                <Metric label="Train samples" value={datasetResult.train_samples.toLocaleString()} size="sm" />
                <Metric label="Eval samples" value={datasetResult.eval_samples.toLocaleString()} size="sm" />
              </Grid>
            </div>
          )}
        </Card>
      </Grid>

      {/* LoRA CONFIG */}
      {modelResult && (
        <Card delay={160}>
          <CardHeader icon="🔧" title="LoRA Configuration" badge={loraResult ? 'applied' : null} />

          <Grid cols={3} gap="var(--space-lg)">
            <Slider label="Rank (r)" value={loraR} min={4} max={64} step={4}
              onChange={(e) => setLoraR(+e.target.value)} />
            <Slider label="Alpha" value={loraAlpha} min={8} max={128} step={8}
              onChange={(e) => setLoraAlpha(+e.target.value)} />
            <Slider label="Dropout" value={loraDropout} min={0} max={0.2} step={0.05}
              onChange={(e) => setLoraDropout(+e.target.value)} />
          </Grid>

          <div style={{ marginTop: 'var(--space-lg)' }}>
            <Button fullWidth loading={loraLoading} onClick={handleApplyLora}>
              🔧 Apply LoRA to Model
            </Button>
          </div>

          {loraResult && (
            <div style={{ marginTop: 'var(--space-lg)' }}>
              <StatusChip status="success">LoRA applied</StatusChip>
              <div style={{
                marginTop: 'var(--space-sm)', fontSize: 12,
                color: 'var(--text-muted)', fontFamily: 'var(--font-mono)',
                padding: '8px 12px', background: 'var(--bg-input)',
                borderRadius: 'var(--radius-xs)', marginBottom: 'var(--space-md)',
              }}>
                Targets: {loraResult.target_modules.join(' · ')}
              </div>
              <Grid cols={3} gap="var(--space-sm)">
                <Metric label="Total" value={loraResult.total_params.toLocaleString()} size="sm" />
                <Metric label="Trainable" value={loraResult.trainable_params.toLocaleString()} size="sm" />
                <Metric label="% Trainable" value={`${loraResult.trainable_pct}%`} size="sm" />
              </Grid>
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
