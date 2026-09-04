import { useState, useEffect, useRef, useCallback } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Area, AreaChart } from 'recharts';
import api from '../hooks/useApi';
import {
  Card, SectionHeader, CardHeader, Metric, StatusChip, Button,
  Slider, Select, Input, Alert, Grid, ProgressBar, Divider,
} from '../components/ui';

export default function Training() {
  const [numEpochs, setNumEpochs] = useState(3);
  const [batchSize, setBatchSize] = useState(4);
  const [gradAccum, setGradAccum] = useState(4);
  const [learningRate, setLearningRate] = useState('0.0002');
  const [outputName, setOutputName] = useState('');

  const [status, setStatus] = useState(null);
  const [losses, setLosses] = useState([]);
  const [isRunning, setIsRunning] = useState(false);
  const [completed, setCompleted] = useState(false);
  const [finalResult, setFinalResult] = useState(null);
  const [error, setError] = useState(null);
  const [ready, setReady] = useState(false);
  const [elapsed, setElapsed] = useState(0);

  const wsRef = useRef(null);
  const pollRef = useRef(null);
  const timerRef = useRef(null);

  const LR_OPTIONS = [
    { value: '0.00001', label: '1e-5' },
    { value: '0.00002', label: '2e-5' },
    { value: '0.00005', label: '5e-5' },
    { value: '0.0001',  label: '1e-4' },
    { value: '0.0002',  label: '2e-4 (default)' },
    { value: '0.0005',  label: '5e-4' },
  ];

  useEffect(() => {
    api.systemInfo().then((info) => {
      setReady(info.lora_applied && info.dataset_loaded);
      setCompleted(info.training_complete);
      if (info.training_complete) {
        api.trainingStatus().then((s) => {
          setFinalResult(s);
          setLosses(s.losses.map((l, i) => ({ step: i + 1, loss: l })));
        });
      }
    });
  }, []);

  const connectWs = useCallback(() => {
    const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${protocol}://${window.location.host}/api/training/ws`);
    wsRef.current = ws;

    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.type === 'log') {
        setStatus(msg);
        if (msg.loss !== undefined) {
          setLosses((prev) => [...prev, { step: msg.step, loss: msg.loss }]);
        }
      }
      if (msg.type === 'complete') {
        setIsRunning(false);
        setCompleted(true);
        setFinalResult(msg);
        clearInterval(timerRef.current);
      }
      if (msg.type === 'error') {
        setIsRunning(false);
        setError(msg.message);
        clearInterval(timerRef.current);
      }
    };

    ws.onclose = () => {
      if (isRunning) startPolling();
    };
  }, [isRunning]);

  const startPolling = useCallback(() => {
    pollRef.current = setInterval(async () => {
      try {
        const s = await api.trainingStatus();
        setStatus(s);
        setLosses(s.losses.map((l, i) => ({ step: i + 1, loss: l })));
        if (s.completed) {
          setIsRunning(false); setCompleted(true); setFinalResult(s);
          clearInterval(pollRef.current); clearInterval(timerRef.current);
        }
        if (s.error) {
          setIsRunning(false); setError(s.error);
          clearInterval(pollRef.current); clearInterval(timerRef.current);
        }
      } catch {}
    }, 2000);
  }, []);

  useEffect(() => () => {
    if (wsRef.current) wsRef.current.close();
    if (pollRef.current) clearInterval(pollRef.current);
    if (timerRef.current) clearInterval(timerRef.current);
  }, []);

  async function handleStart() {
    if (!outputName.trim()) { setError('Enter an output model name'); return; }
    setError(null); setLosses([]); setCompleted(false); setFinalResult(null);
    setIsRunning(true); setElapsed(0);

    timerRef.current = setInterval(() => setElapsed((p) => p + 1), 1000);
    connectWs();

    try {
      await api.startTraining({
        output_name: outputName,
        num_epochs: numEpochs,
        batch_size: batchSize,
        gradient_accumulation: gradAccum,
        learning_rate: parseFloat(learningRate),
      });
    } catch (e) {
      setIsRunning(false); setError(e.message);
      clearInterval(timerRef.current);
    }
  }

  function formatTime(s) {
    const m = Math.floor(s / 60);
    return m > 0 ? `${m}m ${s % 60}s` : `${s}s`;
  }

  if (!ready && !completed) {
    return (
      <div>
        <SectionHeader icon="🚀" title="Training" />
        <Alert type="warning">Complete the setup first — load a model, dataset, and apply LoRA.</Alert>
      </div>
    );
  }

  const progress = status?.progress || (completed ? 1 : 0);

  const CustomTooltip = ({ active, payload }) => {
    if (!active || !payload?.[0]) return null;
    return (
      <div style={{
        background: '#1a1b1e', border: '1px solid var(--border-subtle)',
        borderRadius: 'var(--radius-sm)', padding: '8px 12px', fontSize: 12,
      }}>
        <div style={{ color: 'var(--text-muted)' }}>Step {payload[0].payload.step}</div>
        <div style={{ color: 'var(--accent-coral)', fontFamily: 'var(--font-mono)', fontWeight: 600 }}>
          Loss: {payload[0].value.toFixed(4)}
        </div>
      </div>
    );
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-xl)' }}>
      <SectionHeader
        icon="🚀"
        title="Model Training"
        subtitle="Configure hyperparameters and start the training loop."
      />

      {error && <Alert type="error">{error}</Alert>}

      {/* Config */}
      {!isRunning && !completed && (
        <Card>
          <CardHeader icon="⚙️" title="Training Parameters" />

          <Grid cols={2} gap="var(--space-lg)">
            <Slider label="Epochs" value={numEpochs} min={1} max={10}
              onChange={(e) => setNumEpochs(+e.target.value)} />
            <Slider label="Batch size" value={batchSize} min={1} max={16}
              onChange={(e) => setBatchSize(+e.target.value)} />
            <Slider label="Gradient accumulation" value={gradAccum} min={1} max={16}
              onChange={(e) => setGradAccum(+e.target.value)} />
            <Select label="Learning rate" options={LR_OPTIONS} value={learningRate}
              onChange={(e) => setLearningRate(e.target.value)} />
          </Grid>

          <div style={{
            marginTop: 'var(--space-sm)', fontSize: 12, fontFamily: 'var(--font-mono)',
            color: 'var(--text-muted)', padding: '6px 10px', background: 'var(--bg-input)',
            borderRadius: 'var(--radius-xs)', display: 'inline-block',
          }}>
            Effective batch size: {batchSize * gradAccum}
          </div>

          <Divider />

          <Input label="Output model name" placeholder="my-finetuned-model"
            value={outputName} onChange={(e) => setOutputName(e.target.value)} />

          <div style={{ marginTop: 'var(--space-lg)' }}>
            <Button fullWidth onClick={handleStart}>
              🚀 Start Training
            </Button>
          </div>
        </Card>
      )}

      {/* Live training */}
      {(isRunning || completed) && (
        <>
          <Card glow={isRunning}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 'var(--space-md)' }}>
              <CardHeader
                icon={isRunning ? '🔄' : '✅'}
                title={isRunning ? 'Training in progress...' : 'Training complete'}
              />
              <div style={{ display: 'flex', gap: 'var(--space-sm)', alignItems: 'center' }}>
                {isRunning && (
                  <span style={{ fontSize: 13, fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
                    {formatTime(elapsed)}
                  </span>
                )}
                <StatusChip status={completed ? 'success' : 'info'} pulse={isRunning}>
                  {completed ? 'Done' : `${Math.round(progress * 100)}%`}
                </StatusChip>
              </div>
            </div>

            <ProgressBar value={progress} animated={isRunning} />

            {/* Status line */}
            {status && isRunning && (
              <div style={{
                marginTop: 'var(--space-md)', fontSize: 13, fontFamily: 'var(--font-mono)',
                color: 'var(--text-tertiary)',
              }}>
                Step {status.step}/{status.max_steps}
                {status.loss !== undefined && ` · loss: ${status.loss.toFixed(4)}`}
              </div>
            )}
          </Card>

          {/* Loss chart */}
          {losses.length > 1 && (
            <Card delay={100}>
              <CardHeader icon="📉" title="Loss Curve" badge={`${losses.length} points`} />
              <div style={{ width: '100%', height: 300 }}>
                <ResponsiveContainer>
                  <AreaChart data={losses}>
                    <defs>
                      <linearGradient id="lossGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="#ff6b4a" stopOpacity={0.3} />
                        <stop offset="100%" stopColor="#ff6b4a" stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                    <XAxis dataKey="step" stroke="var(--text-muted)" fontSize={11} tickLine={false} axisLine={false} />
                    <YAxis stroke="var(--text-muted)" fontSize={11} tickLine={false} axisLine={false} domain={['auto', 'auto']} />
                    <Tooltip content={<CustomTooltip />} />
                    <Area type="monotone" dataKey="loss" stroke="#ff6b4a" strokeWidth={2} fill="url(#lossGrad)" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </Card>
          )}

          {/* Final metrics */}
          {completed && finalResult && (
            <Card delay={200}>
              <CardHeader icon="📊" title="Results" />
              <Grid cols={4} gap="var(--space-md)">
                <Metric label="Train loss" value={finalResult.train_loss?.toFixed(4) || '—'} />
                <Metric label="Eval loss" value={finalResult.eval_loss?.toFixed(4) || '—'} />
                <Metric label="Steps" value={finalResult.total_steps || '—'} />
                <Metric label="Runtime" value={finalResult.runtime_seconds ? `${finalResult.runtime_seconds.toFixed(1)}s` : '—'} />
              </Grid>

              {finalResult.train_loss != null && finalResult.eval_loss != null && (() => {
                const gap = finalResult.eval_loss - finalResult.train_loss;
                const verdict = gap < 0.1 ? 'success' : gap < 0.3 ? 'warning' : 'error';
                const msg = gap < 0.1 ? 'No significant overfitting' : gap < 0.3 ? 'Slight overfitting' : 'Overfitting detected';
                return (
                  <div style={{ marginTop: 'var(--space-lg)' }}>
                    <Alert type={verdict}>
                      Train-eval gap: {gap.toFixed(4)} — {msg}
                    </Alert>
                  </div>
                );
              })()}
            </Card>
          )}
        </>
      )}
    </div>
  );
}
