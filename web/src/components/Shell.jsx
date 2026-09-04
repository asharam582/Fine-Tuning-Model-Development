/**
 * Shell — app layout with aurora background, sidebar, and pipeline stepper.
 */
import { useEffect, useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import api from '../hooks/useApi';
import './Shell.css';

const NAV_ITEMS = [
  { to: '/setup',    icon: '⚙️', label: 'Setup',    step: 1 },
  { to: '/training', icon: '🚀', label: 'Training', step: 2 },
  { to: '/testing',  icon: '🧪', label: 'Testing',  step: 3 },
  { to: '/export',   icon: '💾', label: 'Export',    step: 4 },
];

export default function Shell({ systemInfo }) {
  const location = useLocation();
  const [pipelineState, setPipelineState] = useState({
    setup: false, training: false, testing: false, export: false,
  });

  // Poll pipeline state to update stepper
  useEffect(() => {
    const check = () => {
      api.systemInfo().then((info) => {
        setPipelineState({
          setup: info.lora_applied && info.dataset_loaded,
          training: info.training_complete,
          testing: info.training_complete,
          export: info.training_complete,
        });
      }).catch(() => {});
    };
    check();
    const interval = setInterval(check, 5000);
    return () => clearInterval(interval);
  }, []);

  const stepComplete = {
    '/setup': pipelineState.setup,
    '/training': pipelineState.training,
    '/testing': pipelineState.testing,
    '/export': pipelineState.export,
  };

  return (
    <div className="shell">
      {/* Aurora background — subtle version */}
      <div className="aurora-bg" aria-hidden="true">
        <div className="aurora-blade aurora-blade-1" />
        <div className="aurora-blade aurora-blade-2" />
        <div className="aurora-blade aurora-blade-3" />
      </div>

      <aside className="sidebar">
        <div className="sidebar-brand">
          <div className="brand-icon">
            <svg width="24" height="24" viewBox="0 0 22 22" fill="none">
              <rect x="4" y="4" width="14" height="14" rx="3"
                    transform="rotate(45 11 11)"
                    fill="url(#brand-grad)"/>
              <defs>
                <linearGradient id="brand-grad" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stopColor="#ffb347"/>
                  <stop offset="100%" stopColor="#ff2f3a"/>
                </linearGradient>
              </defs>
            </svg>
          </div>
          <span className="brand-name">LoRA Studio</span>
          <span className="brand-version">v0.1</span>
        </div>

        {/* Pipeline stepper */}
        <div className="pipeline-stepper">
          {NAV_ITEMS.map(({ to, step }) => {
            const isActive = location.pathname === to;
            const isDone = stepComplete[to];
            return (
              <div key={to} className="step-dot-wrap">
                <div className={`step-dot ${isDone ? 'done' : ''} ${isActive ? 'active' : ''}`}>
                  {isDone && (
                    <svg width="10" height="10" viewBox="0 0 12 12" fill="none">
                      <path d="M2 6l3 3 5-5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
                    </svg>
                  )}
                </div>
                {step < 4 && <div className={`step-line ${isDone ? 'done' : ''}`} />}
              </div>
            );
          })}
        </div>

        <nav className="sidebar-nav">
          {NAV_ITEMS.map(({ to, icon, label }, i) => (
            <NavLink
              key={to}
              to={to}
              className={({ isActive }) =>
                `nav-item ${isActive ? 'nav-item--active' : ''}`
              }
              style={{ animationDelay: `${i * 50}ms` }}
            >
              <span className="nav-icon">{icon}</span>
              <span className="nav-label">{label}</span>
              {stepComplete[to] && (
                <span className="nav-check">✓</span>
              )}
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-footer">
          {systemInfo && (
            <div className="device-badge">
              <div className={`device-indicator ${systemInfo.mps_available ? 'on' : ''}`}>
                <span className="device-pulse" />
              </div>
              <div className="device-info">
                <span className="device-label">
                  {systemInfo.mps_available ? 'Apple MPS' : 'CPU'}
                </span>
                <span className="device-meta">
                  PyTorch {systemInfo.torch_version}
                </span>
              </div>
            </div>
          )}
        </div>
      </aside>

      <main className="main-content" key={location.pathname}>
        <Outlet />
      </main>
    </div>
  );
}
