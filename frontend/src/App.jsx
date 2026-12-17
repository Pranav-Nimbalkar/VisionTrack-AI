
import { useEffect, useRef, useState } from "react";
import {
  Activity, BarChart3, Camera, CheckCircle2, ChevronRight,
  CircleHelp, Clock3, Download, FileImage, FileVideo,
  LayoutDashboard, Menu, RefreshCw, Search, Settings,
  ShieldCheck, Trash2, Upload, Video, X, Zap,
} from "lucide-react";
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis,
  Tooltip, CartesianGrid, PieChart, Pie, Cell,
} from "recharts";

const API = "http://127.0.0.1:8000/api";

const navigation = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "image", label: "Image Detection", icon: FileImage },
  { id: "video", label: "Video Tracking", icon: FileVideo },
  { id: "live", label: "Live Detection", icon: Camera },
  { id: "analytics", label: "Analytics", icon: BarChart3 },
  { id: "history", label: "Detection History", icon: Clock3 },
  { id: "settings", label: "Settings", icon: Settings },
];

const COLORS = ["#2563eb", "#06b6d4", "#8b5cf6", "#f59e0b", "#10b981", "#f43f5e", "#64748b"];

async function api(path, options = {}) {
  const response = await fetch(`${API}${path}`, options);
  if (!response.ok) {
    let message = "Something went wrong.";
    try {
      const data = await response.json();
      message = data.detail || message;
    } catch {}
    throw new Error(message);
  }
  return response;
}

function formatDate(value) {
  return new Date(value).toLocaleString();
}

function StatCard({ label, value, detail, icon: Icon }) {
  return (
    <div className="stat-card">
      <div className="stat-top">
        <span>{label}</span>
        <span className="stat-icon"><Icon size={19} /></span>
      </div>
      <div className="stat-value">{value}</div>
      <div className="stat-detail">{detail}</div>
    </div>
  );
}

function SectionTitle({ title, description, action }) {
  return (
    <div className="section-title">
      <div>
        <h2>{title}</h2>
        <p>{description}</p>
      </div>
      {action}
    </div>
  );
}

function App() {
  const [page, setPage] = useState("overview");
  const [health, setHealth] = useState(null);
  const [history, setHistory] = useState([]);
  const [analytics, setAnalytics] = useState(null);
  const [settings, setSettings] = useState({
    confidence: 0.5,
    image_size: 384,
    show_confidence: true,
    show_labels: true,
    show_track_ids: true,
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [videoResult, setVideoResult] = useState(null);
  const [liveResult, setLiveResult] = useState(null);
  const [cameraOn, setCameraOn] = useState(false);
  const [search, setSearch] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const intervalRef = useRef(null);
  const frameBusyRef = useRef(false);

  async function refreshData() {
    try {
      const [healthResponse, historyResponse, analyticsResponse, settingsResponse] =
        await Promise.all([
          api("/health"),
          api("/history"),
          api("/analytics"),
          api("/settings"),
        ]);

      setHealth(await healthResponse.json());
      setHistory(await historyResponse.json());
      setAnalytics(await analyticsResponse.json());
      setSettings(await settingsResponse.json());
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => {
    refreshData();
  }, []);

  useEffect(() => {
    return () => stopCamera();
  }, []);

  function navigate(id) {
    setPage(id);
    setError("");
    setResult(null);
    setSelectedFile(null);
    setVideoResult(null);
    setSidebarOpen(false);
  }

  function chooseFile(file) {
    if (!file) return;
    setSelectedFile(file);
    setResult(null);
    setVideoResult(null);
    setError("");
  }

  async function runImageDetection() {
    if (!selectedFile) {
      setError("Choose an image first.");
      return;
    }

    setBusy(true);
    setError("");
    setResult(null);

    try {
      const form = new FormData();
      form.append("file", selectedFile);
      form.append("confidence", settings.confidence);

      const response = await api("/detect/image", {
        method: "POST",
        body: form,
      });

      setResult(await response.json());
      await refreshData();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function runVideoDetection() {
    if (!selectedFile) {
      setError("Choose a video first.");
      return;
    }

    setBusy(true);
    setError("");
    setVideoResult(null);

    try {
      const form = new FormData();
      form.append("file", selectedFile);
      form.append("confidence", settings.confidence);

      const response = await api("/detect/video", {
        method: "POST",
        body: form,
      });

      const data = await response.json();
      setVideoResult(data);
      await refreshData();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function startCamera() {
    setError("");
    setLiveResult(null);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false,
      });

      streamRef.current = stream;
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      setCameraOn(true);

      intervalRef.current = setInterval(sendCameraFrame, 700);
    } catch (err) {
      setError("Could not access the camera. Check browser permissions.");
    }
  }

  async function sendCameraFrame() {
    if (frameBusyRef.current || !videoRef.current || !canvasRef.current) return;

    const video = videoRef.current;
    if (!video.videoWidth || !video.videoHeight) return;

    frameBusyRef.current = true;

    try {
      const canvas = canvasRef.current;
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext("2d").drawImage(video, 0, 0);

      const blob = await new Promise((resolve) =>
        canvas.toBlob(resolve, "image/jpeg", 0.8)
      );

      if (!blob) return;

      const form = new FormData();
      form.append("file", blob, "camera-frame.jpg");
      form.append("confidence", settings.confidence);

      const response = await api("/detect/frame", {
        method: "POST",
        body: form,
      });

      setLiveResult(await response.json());
    } catch (err) {
      setError(err.message);
      stopCamera();
    } finally {
      frameBusyRef.current = false;
    }
  }

  function stopCamera() {
    if (intervalRef.current) clearInterval(intervalRef.current);
    intervalRef.current = null;

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) videoRef.current.srcObject = null;

    setCameraOn(false);
  }

  async function saveSettings() {
    setBusy(true);
    setError("");

    try {
      const response = await api("/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(settings),
      });
      setSettings(await response.json());
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function deleteRecord(id) {
    try {
      await api(`/history/${id}`, { method: "DELETE" });
      await refreshData();
    } catch (err) {
      setError(err.message);
    }
  }

  async function clearHistory() {
    if (!window.confirm("Delete all detection history?")) return;
    try {
      await api("/history", { method: "DELETE" });
      await refreshData();
    } catch (err) {
      setError(err.message);
    }
  }

  async function exportCSV() {
    try {
      const response = await api("/export/csv");
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "visiontrack_history.csv";
      link.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err.message);
    }
  }

  const filteredHistory = history.filter((item) =>
    `${item.filename} ${item.mode}`.toLowerCase().includes(search.toLowerCase())
  );

  const classData = Object.entries(analytics?.class_distribution || {}).map(
    ([name, value]) => ({ name, value })
  );

  const modeData = Object.entries(analytics?.mode_distribution || {}).map(
    ([name, value]) => ({ name, value })
  );

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark"><Activity size={23} /></div>
          <div>
            <strong>VisionTrack<span> AI</span></strong>
            <small>OBJECT INTELLIGENCE</small>
          </div>
          <button className="mobile-close" onClick={() => setSidebarOpen(false)}>
            <X size={19} />
          </button>
        </div>

        <div className="nav-label">WORKSPACE</div>
        <nav>
          {navigation.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={`nav-link ${page === id ? "active" : ""}`}
              onClick={() => navigate(id)}
            >
              <Icon size={19} />
              <span>{label}</span>
              {page === id && <ChevronRight size={16} className="nav-chevron" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="system-card">
            <div className="system-heading">
              <span className={`status-dot ${health?.status === "online" ? "online" : ""}`} />
              System status
            </div>
            <strong>{health?.status === "online" ? "All systems operational" : "Connecting..."}</strong>
            <small>YOLOv8n · ByteTrack</small>
          </div>
          <div className="profile">
            <div className="avatar">VT</div>
            <div><strong>VisionTrack User</strong><small>Local workspace</small></div>
          </div>
        </div>
      </aside>

      {sidebarOpen && <div className="mobile-overlay" onClick={() => setSidebarOpen(false)} />}

      <main className="main-area">
        <header className="topbar">
          <button className="menu-button" onClick={() => setSidebarOpen(true)}>
            <Menu size={21} />
          </button>
          <div className="breadcrumb">Workspace <ChevronRight size={14} /> <strong>{navigation.find((n) => n.id === page)?.label}</strong></div>
          <div className="topbar-right">
            <span className={`connection ${health?.status === "online" ? "connected" : ""}`}>
              <span className="status-dot" /> {health?.status === "online" ? "API Connected" : "API Offline"}
            </span>
            <button className="icon-button" title="Refresh data" onClick={refreshData}><RefreshCw size={18} /></button>
          </div>
        </header>

        <div className="page-content">
          {error && (
            <div className="error-banner">
              <span>{error}</span>
              <button onClick={() => setError("")}><X size={17} /></button>
            </div>
          )}

          {page === "overview" && (
            <>
              <SectionTitle
                title="Overview"
                description="Monitor your object detection and tracking workspace."
                action={<button className="primary-button" onClick={() => navigate("image")}><Zap size={17} /> New Detection</button>}
              />

              <div className="welcome-card">
                <div>
                  <span className="eyebrow">VISIONTRACK INTELLIGENCE</span>
                  <h2>See more. Understand faster.</h2>
                  <p>Detect, track, and analyze objects in images, videos, and live camera feeds.</p>
                  <button className="welcome-button" onClick={() => navigate("image")}>Start detecting <ChevronRight size={16} /></button>
                </div>
                <div className="welcome-art"><Activity size={100} strokeWidth={1.1} /></div>
              </div>

              <div className="stats-grid">
                <StatCard label="Total Detection Runs" value={analytics?.total_runs ?? 0} detail="Recorded sessions" icon={Activity} />
                <StatCard label="Objects Detected" value={analytics?.total_objects ?? 0} detail="Across all sessions" icon={ShieldCheck} />
                <StatCard label="Avg. Processing Time" value={`${analytics?.average_processing_time ?? 0}s`} detail="Per detection run" icon={Zap} />
                <StatCard label="History Records" value={history.length} detail="Saved in this session" icon={Clock3} />
              </div>

              <div className="content-grid">
                <section className="panel">
                  <div className="panel-heading"><div><h3>Recent Activity</h3><p>Your latest detection sessions</p></div><button className="text-button" onClick={() => navigate("history")}>View all <ChevronRight size={15} /></button></div>
                  {history.length === 0 ? <EmptyState text="No detection activity yet. Run your first detection to see it here." /> :
                    <div className="activity-list">
                      {history.slice(0, 5).map((item) => (
                        <div className="activity-row" key={item.id}>
                          <div className="activity-icon">{item.mode === "Image" ? <FileImage size={18} /> : <FileVideo size={18} />}</div>
                          <div className="activity-info"><strong>{item.filename}</strong><small>{item.mode} · {formatDate(item.date)}</small></div>
                          <div className="activity-count">{item.objects} objects</div>
                        </div>
                      ))}
                    </div>
                  }
                </section>
                <section className="panel">
                  <div className="panel-heading"><div><h3>Detection Modes</h3><p>Usage by input type</p></div></div>
                  {modeData.length ? <div className="chart-wrap"><ResponsiveContainer width="100%" height={220}><PieChart><Pie data={modeData} dataKey="value" nameKey="name" innerRadius={58} outerRadius={84} paddingAngle={4}>{modeData.map((entry, i) => <Cell key={entry.name} fill={COLORS[i % COLORS.length]} />)}</Pie><Tooltip /></PieChart></ResponsiveContainer><div className="legend">{modeData.map((item, i) => <span key={item.name}><i style={{ background: COLORS[i % COLORS.length] }} />{item.name} <b>{item.value}</b></span>)}</div></div> : <EmptyState text="Your detection mode statistics will appear here." />}
                </section>
              </div>
            </>
          )}

          {page === "image" && (
            <>
              <SectionTitle title="Image Detection" description="Upload an image to detect and classify objects using YOLOv8n." />
              <div className="panel upload-panel">
                <div className="upload-zone">
                  <div className="upload-icon"><FileImage size={30} /></div>
                  <h3>Upload an image</h3>
                  <p>Choose a JPG, PNG, or other supported image file.</p>
                  <label className="primary-button file-button"><Upload size={17} /> Choose Image<input type="file" accept="image/*" onChange={(e) => chooseFile(e.target.files?.[0])} hidden /></label>
                  {selectedFile && <div className="selected-file"><CheckCircle2 size={16} /> {selectedFile.name}</div>}
                </div>
                <div className="control-row">
                  <label>Confidence threshold <strong>{Math.round(settings.confidence * 100)}%</strong><input type="range" min="5" max="100" value={settings.confidence * 100} onChange={(e) => setSettings({ ...settings, confidence: Number(e.target.value) / 100 })} /></label>
                  <button className="primary-button" disabled={busy || !selectedFile} onClick={runImageDetection}>{busy ? "Processing..." : <><Zap size={17} /> Run Detection</>}</button>
                </div>
              </div>
              {result && <div className="result-grid">
                <section className="panel"><div className="panel-heading"><div><h3>Annotated Image</h3><p>Detection output</p></div></div><img className="result-image" src={`data:image/jpeg;base64,${result.image}`} alt="Detection result" /></section>
                <section className="panel"><div className="panel-heading"><div><h3>Detection Summary</h3><p>{result.total_objects} objects found</p></div></div><div className="result-metric"><strong>{result.total_objects}</strong><span>Total objects</span></div><div className="detection-list">{result.detections.map((d, i) => <div className="detection-row" key={i}><span>{d.class}</span><strong>{(d.confidence * 100).toFixed(1)}%</strong></div>)}</div><p className="muted-text">Processing time: {result.processing_time}s</p></section>
              </div>}
            </>
          )}

          {page === "video" && (
            <>
              <SectionTitle title="Video Tracking" description="Track objects across video frames with persistent ByteTrack IDs." />
              <div className="panel upload-panel">
                <div className="upload-zone">
                  <div className="upload-icon"><FileVideo size={30} /></div>
                  <h3>Upload a video</h3>
                  <p>Supported formats: MP4, AVI, MOV, MKV.</p>
                  <label className="primary-button file-button"><Upload size={17} /> Choose Video<input type="file" accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska" hidden onChange={(e) => chooseFile(e.target.files?.[0])} /></label>
                  {selectedFile && <div className="selected-file"><CheckCircle2 size={16} /> {selectedFile.name}</div>}
                </div>
                <div className="control-row">
                  <label>Confidence threshold <strong>{Math.round(settings.confidence * 100)}%</strong><input type="range" min="5" max="100" value={settings.confidence * 100} onChange={(e) => setSettings({ ...settings, confidence: Number(e.target.value) / 100 })} /></label>
                  <button className="primary-button" disabled={busy || !selectedFile} onClick={runVideoDetection}>{busy ? "Processing video..." : <><Zap size={17} /> Process Video</>}</button>
                </div>
              </div>
              {busy && <div className="panel processing"><RefreshCw className="spin" /> Processing video frames. Please keep this page open.</div>}
              {videoResult && <div className="panel result-panel"><div className="panel-heading"><div><h3>Video Processing Complete</h3><p>{videoResult.frames_processed} frames processed</p></div><a className="primary-button link-button" href={`${API.replace("/api", "")}${videoResult.video_url}`} target="_blank" rel="noreferrer"><Download size={17} /> View Processed Video</a></div><div className="stats-grid compact"><StatCard label="Unique Tracked Objects" value={videoResult.unique_tracked_objects} detail="Unique track IDs" icon={Activity} /><StatCard label="Frames Processed" value={videoResult.frames_processed} detail="Video frames" icon={Video} /><StatCard label="Processing FPS" value={videoResult.processing_fps} detail="Frames per second" icon={Zap} /><StatCard label="Processing Time" value={`${videoResult.processing_time}s`} detail="Total elapsed time" icon={Clock3} /></div><div className="detection-list">{Object.entries(videoResult.class_counts).map(([name, count]) => <div className="detection-row" key={name}><span>{name}</span><strong>{count}</strong></div>)}</div></div>}
            </>
          )}

          {page === "live" && (
            <>
              <SectionTitle title="Live Detection" description="Use your browser camera for real-time object detection." />
              <div className="panel live-panel">
                <div className="live-preview">
                  <video ref={videoRef} muted playsInline className={cameraOn ? "camera-visible" : "camera-hidden"} />
                  {!cameraOn && <div className="camera-placeholder"><Camera size={46} /><h3>Camera is not active</h3><p>Start your camera to begin live detection.</p></div>}
                </div>
                <canvas ref={canvasRef} className="hidden-canvas" />
                <div className="live-controls">
                  {!cameraOn ? <button className="primary-button" onClick={startCamera}><Camera size={17} /> Start Camera</button> : <button className="danger-button" onClick={stopCamera}><X size={17} /> Stop Camera</button>}
                  <span className={`live-status ${cameraOn ? "recording" : ""}`}><i /> {cameraOn ? "LIVE" : "OFFLINE"}</span>
                </div>
              </div>
              {liveResult && <div className="panel"><div className="panel-heading"><div><h3>Latest Frame Analysis</h3><p>{liveResult.total_objects} objects detected in latest frame</p></div><span className="metric-pill">{liveResult.fps_processing} processing FPS</span></div><img className="result-image live-result-image" src={`data:image/jpeg;base64,${liveResult.image}`} alt="Live detection frame" /><div className="detection-list">{liveResult.detections.map((d, i) => <div className="detection-row" key={i}><span>{d.class}{d.track_id != null ? ` · ID ${d.track_id}` : ""}</span><strong>{(d.confidence * 100).toFixed(1)}%</strong></div>)}</div></div>}
              <p className="muted-text">Camera access is handled by your browser. Live frames are sent to the local FastAPI server for inference.</p>
            </>
          )}

          {page === "analytics" && (
            <>
              <SectionTitle title="Analytics" description="Explore detection activity and object class distribution." action={<button className="outline-button" onClick={refreshData}><RefreshCw size={16} /> Refresh</button>} />
              <div className="stats-grid">
                <StatCard label="Detection Runs" value={analytics?.total_runs ?? 0} detail="Total recorded sessions" icon={Activity} />
                <StatCard label="Objects Detected" value={analytics?.total_objects ?? 0} detail="Across all runs" icon={ShieldCheck} />
                <StatCard label="Average Processing" value={`${analytics?.average_processing_time ?? 0}s`} detail="Per session" icon={Zap} />
                <StatCard label="Tracked Classes" value={classData.length} detail="Distinct object classes" icon={BarChart3} />
              </div>
              <div className="content-grid">
                <section className="panel"><div className="panel-heading"><div><h3>Object Class Distribution</h3><p>Detection counts by class</p></div></div>{classData.length ? <ResponsiveContainer width="100%" height={300}><BarChart data={classData} margin={{ top: 10, right: 10, left: -15, bottom: 5 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" tick={{ fontSize: 12 }} /><YAxis allowDecimals={false} tick={{ fontSize: 12 }} /><Tooltip /><Bar dataKey="value" fill="#2563eb" radius={[6, 6, 0, 0]} /></BarChart></ResponsiveContainer> : <EmptyState text="Run some detections to populate this chart." />}</section>
                <section className="panel"><div className="panel-heading"><div><h3>Detection Modes</h3><p>Sessions by mode</p></div></div>{modeData.length ? <ResponsiveContainer width="100%" height={300}><PieChart><Pie data={modeData} dataKey="value" nameKey="name" outerRadius={100} label>{modeData.map((entry, i) => <Cell key={entry.name} fill={COLORS[i % COLORS.length]} />)}</Pie><Tooltip /></PieChart></ResponsiveContainer> : <EmptyState text="No mode data available yet." />}</section>
              </div>
            </>
          )}

          {page === "history" && (
            <>
              <SectionTitle title="Detection History" description="Review and manage your recorded detection sessions." action={<button className="outline-button" onClick={exportCSV}><Download size={16} /> Export CSV</button>} />
              <div className="panel">
                <div className="table-toolbar"><div className="search-box"><Search size={17} /><input placeholder="Search filename or mode..." value={search} onChange={(e) => setSearch(e.target.value)} /></div><button className="danger-outline" onClick={clearHistory} disabled={!history.length}><Trash2 size={16} /> Clear History</button></div>
                <div className="table-scroll"><table><thead><tr><th>File</th><th>Mode</th><th>Date</th><th>Objects</th><th>Processing</th><th>Action</th></tr></thead><tbody>{filteredHistory.map((item) => <tr key={item.id}><td><strong>{item.filename}</strong></td><td><span className="table-tag">{item.mode}</span></td><td>{formatDate(item.date)}</td><td>{item.objects}</td><td>{item.processing_time}s</td><td><button className="delete-button" title="Delete record" onClick={() => deleteRecord(item.id)}><Trash2 size={16} /></button></td></tr>)}</tbody></table></div>
                {!filteredHistory.length && <EmptyState text="No matching detection records found." />}
                <div className="table-footer">{filteredHistory.length} record(s)</div>
              </div>
            </>
          )}

          {page === "settings" && (
            <>
              <SectionTitle title="Settings" description="Configure model inference and visualization preferences." />
              <section className="panel settings-panel">
                <div className="settings-heading"><div className="settings-icon"><Zap size={20} /></div><div><h3>Detection Configuration</h3><p>Adjust how the model processes input.</p></div></div>
                <div className="setting-item"><div><strong>Confidence Threshold</strong><p>Minimum confidence required to display a detection.</p></div><div className="setting-control"><strong>{Math.round(settings.confidence * 100)}%</strong><input type="range" min="5" max="100" value={settings.confidence * 100} onChange={(e) => setSettings({ ...settings, confidence: Number(e.target.value) / 100 })} /></div></div>
                <div className="setting-item"><div><strong>Inference Image Size</strong><p>Higher sizes may improve detection of smaller objects.</p></div><select value={settings.image_size} onChange={(e) => setSettings({ ...settings, image_size: Number(e.target.value) })}><option value="320">320 px</option><option value="384">384 px</option><option value="416">416 px</option><option value="512">512 px</option><option value="640">640 px</option><option value="768">768 px</option><option value="1024">1024 px</option></select></div>
                <div className="settings-heading second"><div className="settings-icon"><Settings size={20} /></div><div><h3>Visualization</h3><p>Choose what appears on annotated frames.</p></div></div>
                {[["show_labels", "Show object labels", "Display detected object class names."], ["show_confidence", "Show confidence scores", "Display confidence values on bounding boxes."], ["show_track_ids", "Show tracking IDs", "Enable track ID labels where supported."]].map(([key, label, description]) => <div className="setting-item" key={key}><div><strong>{label}</strong><p>{description}</p></div><label className="switch"><input type="checkbox" checked={settings[key]} onChange={(e) => setSettings({ ...settings, [key]: e.target.checked })} /><span /></label></div>)}
                <div className="settings-actions"><button className="primary-button" onClick={saveSettings} disabled={busy}>{busy ? "Saving..." : "Save Settings"}</button></div>
              </section>
              <section className="panel about-panel"><div className="settings-heading"><div className="settings-icon"><ShieldCheck size={20} /></div><div><h3>About VisionTrack AI</h3><p>Local object detection and tracking workspace.</p></div></div><div className="about-grid"><div><span>Detection model</span><strong>YOLOv8n</strong></div><div><span>Tracking algorithm</span><strong>ByteTrack</strong></div><div><span>Backend</span><strong>FastAPI</strong></div><div><span>Frontend</span><strong>React + Vite</strong></div></div></section>
            </>
          )}

          <footer className="footer"><span>VisionTrack AI</span><span>YOLOv8n · ByteTrack · FastAPI</span></footer>
        </div>
      </main>
    </div>
  );
}

function EmptyState({ text }) {
  return <div className="empty-state"><div><CircleHelp size={24} /></div><p>{text}</p></div>;
}

export default App;
