import { useState, useEffect } from 'react';
import { Routes, Route, Navigate } from 'react-router-dom';
import api from './hooks/useApi';
import Shell from './components/Shell';
import Setup from './pages/Setup';
import Training from './pages/Training';
import Testing from './pages/Testing';
import Export from './pages/Export';

function App() {
  const [systemInfo, setSystemInfo] = useState(null);

  useEffect(() => {
    api.systemInfo()
      .then(setSystemInfo)
      .catch((e) => console.error('Failed to reach API:', e.message));
  }, []);

  return (
    <Routes>
      <Route element={<Shell systemInfo={systemInfo} />}>
        <Route path="/setup" element={<Setup />} />
        <Route path="/training" element={<Training />} />
        <Route path="/testing" element={<Testing />} />
        <Route path="/export" element={<Export />} />
        <Route path="*" element={<Navigate to="/setup" replace />} />
      </Route>
    </Routes>
  );
}

export default App;
