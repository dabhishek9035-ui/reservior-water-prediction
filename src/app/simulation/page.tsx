'use client';

import { useEffect, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { AlertTriangle, ArrowDownToLine, CloudRain, ExternalLink, MapPin, ShieldAlert, Waves } from 'lucide-react';
import { fetchDams, fetchForecast, fetchHistory, fetchRainfallReference } from '@/data/api';
import type { Dam, Forecast } from '@/data/types';
import { Eyebrow, PageHeading } from '@/components/Ui';
import { useAppStore } from '@/state/store';

const SIMULATION_CSS = `
.simulation-page{--cy:#5de1ee;--cy2:#b4f6fa;--ink:#eefcfd;--mut:#9dbcc4;--dim:#6f8f98;--line:rgba(150,230,242,.18);--mono:var(--font-mono,ui-monospace,SFMono-Regular,Menlo,Consolas,monospace);position:relative;z-index:1;max-width:1480px;margin:0 auto;padding:0 clamp(16px,3.4vw,56px) 90px;color:var(--ink)}
.simulation-page p{color:var(--mut);margin:0;line-height:1.55}.simulation-page h2{margin:4px 0 2px;font-size:clamp(20px,1.7vw,26px);font-weight:600;color:var(--ink)}
.simulation-page .sim-heading{display:flex;justify-content:space-between;align-items:flex-end;gap:20px;margin:30px 0 24px}.simulation-page .sim-status{padding:10px 14px;border:1px solid var(--line);border-radius:999px;background:rgba(3,14,19,.7);font:10px var(--mono);letter-spacing:.08em;color:var(--cy2);white-space:nowrap}
.simulation-page .glass-card{position:relative;background:linear-gradient(180deg,rgba(5,20,27,.84),rgba(3,11,16,.78));border:1px solid var(--line);border-radius:18px;padding:20px 22px;backdrop-filter:blur(12px) saturate(1.2);box-shadow:0 22px 50px -28px rgba(0,0,0,.95),inset 0 1px 0 rgba(160,240,250,.07)}
.simulation-page .sim-controls{display:grid;grid-template-columns:1.1fr 1fr 1fr;gap:20px;align-items:end;margin-bottom:18px}.simulation-page .control{display:flex;flex-direction:column;gap:9px;min-width:0}.simulation-page .control label,.simulation-page .control-label{display:flex;justify-content:space-between;gap:8px;color:var(--mut);font-size:13px}.simulation-page .control strong{font:600 13px var(--mono);color:var(--cy2)}.simulation-page select,.simulation-page input[type=number]{height:46px;width:100%;padding:0 12px;border:1px solid var(--line);border-radius:12px;background:rgba(2,10,14,.7);color:var(--ink);font:500 14px var(--mono);color-scheme:dark}.simulation-page input[type=range]{width:100%;accent-color:var(--cy);margin:8px 0}.simulation-page .range-value{display:flex;justify-content:space-between;color:var(--dim);font:10px var(--mono)}
.simulation-page .sim-layout{display:grid;grid-template-columns:minmax(0,1fr) 390px;gap:18px;align-items:start}.simulation-page .sim-main{display:grid;gap:18px;min-width:0}.simulation-page .card-head{display:flex;justify-content:space-between;align-items:flex-start;gap:14px;margin-bottom:16px}.simulation-page .data-label{display:block;font:500 10px var(--mono);letter-spacing:.12em;color:var(--dim);text-transform:uppercase}.simulation-page .tag{padding:6px 10px;border:1px solid rgba(93,225,238,.28);border-radius:999px;color:var(--cy);background:rgba(93,225,238,.06);font:10px var(--mono);white-space:nowrap}
.simulation-page .scenario-banner{display:flex;align-items:flex-start;gap:12px;margin-bottom:18px;padding:13px 15px;border:1px solid rgba(255,203,113,.32);border-radius:13px;background:rgba(145,94,25,.12);color:#ffe1aa;font-size:12px;line-height:1.55}.simulation-page .scenario-banner svg{flex:none;margin-top:1px}
.simulation-page .kpi-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.simulation-page .kpi{min-width:0;padding:14px;border-radius:14px;border:1px solid var(--line);background:rgba(2,10,14,.48)}.simulation-page .kpi strong{display:block;margin:7px 0 4px;font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}.simulation-page .kpi small{font-size:12px;color:var(--mut);font-weight:400}.simulation-page .kpi p{font-size:11px}.simulation-page .risk-low{color:#79e3bd}.simulation-page .risk-watch{color:#ffd078}.simulation-page .risk-high{color:#ff969d}
.simulation-page .level-track{height:16px;position:relative;margin:18px 0 7px;border-radius:99px;background:linear-gradient(90deg,rgba(93,225,238,.12),rgba(255,208,120,.22),rgba(255,120,130,.34));border:1px solid var(--line)}.simulation-page .level-pin{position:absolute;top:50%;width:14px;height:25px;transform:translate(-50%,-50%);border:2px solid #03151a;border-radius:99px;background:var(--cy);box-shadow:0 0 0 1px var(--cy),0 0 12px rgba(93,225,238,.65)}.simulation-page .level-pin.projected{background:#ffc971;box-shadow:0 0 0 1px #ffc971,0 0 12px rgba(255,201,113,.6)}.simulation-page .track-labels{display:flex;justify-content:space-between;color:var(--dim);font:10px var(--mono)}
.simulation-page .region-list{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}.simulation-page .region{padding:12px;border-radius:12px;background:rgba(2,10,14,.48);border:1px solid var(--line)}.simulation-page .region strong{display:block;font-size:13px}.simulation-page .region span{display:block;margin-top:4px;color:var(--dim);font-size:11px}.simulation-page .crop-note{margin-top:13px;padding:12px 14px;background:rgba(2,10,14,.48);border-radius:12px;border:1px dashed rgba(150,230,242,.2);font-size:12px}
.simulation-page .map-column{position:sticky;top:104px;display:grid;gap:14px;border-radius:18px}.simulation-page .map-card{padding:17px}.simulation-page .map-viewport{height:310px;overflow:hidden;border-radius:12px;border:1px solid var(--line);background:#07171d}.simulation-page .map-viewport iframe{display:block;width:100%;height:100%;border:0}.simulation-page .map-zoom{display:grid;grid-template-columns:1fr auto;align-items:center;gap:8px;margin:12px 2px 0}.simulation-page .map-zoom input{accent-color:var(--cy);width:100%}.simulation-page .map-zoom span{color:var(--dim);font:10px var(--mono)}.simulation-page .map-caption{margin-top:9px;font-size:11px;color:var(--dim)}
.simulation-page .rain-list{display:flex;gap:6px;flex-wrap:wrap}.simulation-page .rain-day{flex:1;min-width:68px;padding:9px 6px;border-radius:10px;background:rgba(2,10,14,.5);text-align:center}.simulation-page .rain-day span,.simulation-page .rain-day strong{display:block}.simulation-page .rain-day span{font:9px var(--mono);color:var(--dim)}.simulation-page .rain-day strong{margin-top:5px;font-size:12px;color:var(--cy2)}.simulation-page .inline-note{font-size:11px;color:var(--dim);margin-top:10px!important}
.simulation-page .forecast-days{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:7px}.simulation-page .forecast-day{min-width:0;padding:10px 5px;border:1px solid var(--line);border-radius:11px;background:rgba(2,10,14,.48);text-align:center}.simulation-page .forecast-day span,.simulation-page .forecast-day strong{display:block}.simulation-page .forecast-day span{font:9px var(--mono);color:var(--dim)}.simulation-page .forecast-day strong{margin-top:6px;font-size:12px;color:var(--cy2);white-space:nowrap}.simulation-page .forecast-day i{display:block;height:3px;margin-top:8px;border-radius:99px;background:var(--cy);opacity:.8}
.simulation-page .duration-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.simulation-page .duration-result{grid-column:1/-1;padding:14px;border-radius:13px;background:rgba(93,225,238,.07);border:1px solid rgba(93,225,238,.22)}.simulation-page .duration-result strong{display:block;margin-top:4px;font-size:22px;color:var(--cy2)}.simulation-page .safety-list{display:grid;gap:10px}.simulation-page .safety-item{display:flex;align-items:flex-start;gap:10px;color:var(--mut);font-size:12px;line-height:1.5}.simulation-page .safety-item svg{color:var(--cy);flex:none;margin-top:1px}.simulation-page .official-link{display:inline-flex;align-items:center;gap:7px;margin-top:14px;color:var(--cy2);font-size:12px;text-decoration:underline;text-underline-offset:3px}.simulation-page .sim-footnote{padding:5px 4px;color:var(--dim);font-size:11px}
@media(max-width:950px){.simulation-page .sim-layout{grid-template-columns:1fr}.simulation-page .map-column{position:static;grid-template-columns:1fr 1fr}.simulation-page .map-column .rain-card{grid-column:1/-1}}
@media(max-width:680px){.simulation-page{padding-top:20px}.simulation-page .sim-heading{align-items:flex-start;flex-direction:column;margin:18px 0}.simulation-page .sim-status{white-space:normal}.simulation-page .sim-controls{grid-template-columns:1fr;gap:13px}.simulation-page .sim-layout{gap:13px}.simulation-page .glass-card{padding:16px}.simulation-page .kpi-grid{grid-template-columns:1fr}.simulation-page .region-list{grid-template-columns:1fr}.simulation-page .map-column{grid-template-columns:1fr}.simulation-page .map-column .rain-card{grid-column:auto}.simulation-page .map-viewport{height:280px}.simulation-page .duration-grid{grid-template-columns:1fr}.simulation-page .duration-result{grid-column:auto}.simulation-page .forecast-days{grid-template-columns:repeat(4,minmax(0,1fr))}}
`;

const REGION_INFO: Record<string, { nearby: string[]; affected: string[] }> = {
  almatti: { nearby: ['Almatti', 'Muddebihal', 'Bagalkote'], affected: ['Bagalkote', 'Vijayapura', 'Raichur', 'Yadgir'] },
  bhadra: { nearby: ['Lakkavalli', 'Bhadravathi', 'Tarikere'], affected: ['Shivamogga', 'Chikkamagaluru', 'Davanagere'] },
  hemavathy: { nearby: ['Gorur', 'Hassan', 'Holenarasipura'], affected: ['Hassan', 'Mandya', 'Tumakuru'] },
  kabini: { nearby: ['H D Kote', 'Nanjangud', 'Saragur'], affected: ['Mysuru', 'Chamarajanagar'] },
  krsagara: { nearby: ['Srirangapatna', 'Mysuru', 'Mandya'], affected: ['Mandya', 'Mysuru', 'Bengaluru South'] },
  linganamakki: { nearby: ['Jog Falls', 'Sagara', 'Kargal'], affected: ['Shivamogga', 'Uttara Kannada', 'Honnavar'] },
  malaprabha: { nearby: ['Saundatti', 'Naviluteertha', 'Ramdurg'], affected: ['Belagavi', 'Bagalkote', 'Dharwad'] },
  supa: { nearby: ['Joida', 'Dandeli', 'Ganeshgudi'], affected: ['Uttara Kannada', 'Karwar'] },
  tungabhadra: { nearby: ['Hosapete', 'Hampi', 'Kamalapuram'], affected: ['Vijayanagara', 'Koppal', 'Raichur', 'Ballari'] },
  vanivilasa_sagar: { nearby: ['Hiriyur', 'Challakere', 'Hosadurga'], affected: ['Chitradurga', 'Tumakuru'] },
};

const clamp = (n: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, n));
const format = (n: number, digits = 1) => n.toLocaleString('en-IN', { maximumFractionDigits: digits });

function mapUrl(dam: Dam, zoom: number) {
  const span = 0.24 / Math.pow(2, zoom - 8);
  const bbox = [dam.lng - span, dam.lat - span * 0.7, dam.lng + span, dam.lat + span * 0.7].join('%2C');
  return `https://www.openstreetmap.org/export/embed.html?bbox=${bbox}&layer=mapnik&marker=${dam.lat}%2C${dam.lng}`;
}

export default function SimulationPage() {
  const damsQuery = useQuery({ queryKey: ['dams'], queryFn: ({ signal }) => fetchDams(signal) });
  const dams = damsQuery.data ?? [];
  const [damId, setDamId] = useState('');
  const dam = dams.find((item) => item.id === damId) ?? dams[0];
  const [level, setLevel] = useState<number | null>(null);
  const [rainTotal, setRainTotal] = useState(100);
  const [zoom, setZoom] = useState(9);
  const [deliveryVolume, setDeliveryVolume] = useState('');
  const [deliveryRate, setDeliveryRate] = useState('');
  const setTankLevels = useAppStore((state) => state.setTankLevels);

  const rainfallQuery = useQuery({
    queryKey: ['rainfall-reference', dam?.id],
    queryFn: ({ signal }) => fetchRainfallReference(dam!.id, signal),
    enabled: !!dam,
    staleTime: 60_000,
  });
  const predictionQuery = useQuery<Forecast>({
    queryKey: ['simulation-model-reference', dam?.id],
    queryFn: async ({ signal }) => {
      const asOf = dam!.lastRecorded.date;
      const history = await fetchHistory(dam!, asOf, 365, signal);
      return fetchForecast(dam!, history, asOf, 7, signal);
    },
    enabled: !!dam,
    staleTime: 5 * 60_000,
    retry: false,
  });

  const chosenLevel = level ?? dam?.lastRecorded.level ?? 0;
  const range = dam ? Math.max(1, dam.maxLevel - dam.minLevel) : 1;
  const simulatedRise = rainTotal * 0.01;
  const simulatedLevel = chosenLevel + simulatedRise;
  const fill = dam ? clamp((chosenLevel - dam.minLevel) / range, 0, 1) : 0;
  const projectedFill = dam ? clamp((simulatedLevel - dam.minLevel) / range, 0, 1) : 0;
  useEffect(() => {
    if (dam) setTankLevels(fill, projectedFill, true);
  }, [dam?.id, fill, projectedFill, setTankLevels]);
  const margin = dam ? dam.maxLevel - simulatedLevel : 0;
  const pressure = margin <= range * 0.02 ? 'Elevated scenario' : margin <= range * 0.1 ? 'Monitor scenario' : 'Lower scenario';
  const pressureClass = pressure === 'Elevated scenario' ? 'risk-high' : pressure === 'Monitor scenario' ? 'risk-watch' : 'risk-low';
  const placeInfo = dam ? REGION_INFO[dam.id] : undefined;
  const nearby = placeInfo?.nearby ?? dam?.nearbyPlaces ?? [];
  const affected = placeInfo?.affected ?? dam?.affectedRegions ?? [];
  const cropImpact = pressure === 'Elevated scenario'
    ? 'If fields are inundated, prolonged standing water can damage many non-flood-tolerant crops; move harvested produce and stored seed or fertiliser to a dry, raised place when safe. Actual losses depend on crop, growth stage, soil, and flood depth.'
    : pressure === 'Monitor scenario'
      ? 'No field inundation is calculated here. Review low-lying plots, drainage, and storage areas, and follow local advisories if water rises.'
      : 'This scenario does not indicate proximity to the selected reservoir threshold. It cannot rule out local flooding from river, drain, or rainwater overflow.';
  const volumeValue = Number(deliveryVolume) || 0;
  const rateValue = Number(deliveryRate) || 0;
  const irrigationHours = rateValue > 0 ? volumeValue / rateValue : 0;
  const latestRain = rainfallQuery.data?.points ?? [];
  const latestRainTotal = latestRain.reduce((sum, point) => sum + point.rainfall_mm, 0);
  const rainfallStamp = rainfallQuery.data?.latest_date;
  const modelForecast = predictionQuery.data;
  const modelForecastEnd = modelForecast?.predictions.at(-1);
  const iframeUrl = useMemo(() => dam ? mapUrl(dam, zoom) : '', [dam, zoom]);

  const chooseDam = (value: string) => {
    setDamId(value);
    setLevel(null);
  };

  return <>
    <style>{SIMULATION_CSS}</style>
    <section className="simulation-page">
      <div className="sim-heading">
        <PageHeading label="SCENARIO EXPLORER" title={<>Explore a<br /><span>flood scenario.</span></>} description="Choose a reservoir level and rainfall total to explore a simple seven-day water-level and exposure scenario." />
        <div className="sim-status">SIMULATION ONLY · NOT AN ALERT OR OPERATING PLAN</div>
      </div>

      {damsQuery.isError && <div className="glass-card"><strong>Reservoir information could not be loaded.</strong><p>Check the API connection and try again.</p></div>}
      {!dam && !damsQuery.isError && <div className="glass-card"><p>Loading reservoir register…</p></div>}

      {dam && <>
        <section className="glass-card sim-controls" aria-label="Scenario controls">
          <div className="control">
            <label htmlFor="sim-dam">Reservoir</label>
            <select id="sim-dam" value={dam.id} onChange={(event) => chooseDam(event.target.value)}>{dams.map((item) => <option value={item.id} key={item.id}>{item.name}</option>)}</select>
          </div>
          <div className="control">
            <div className="control-label"><label htmlFor="sim-level">Starting reservoir level</label><strong>{format(chosenLevel)} {dam.unit}</strong></div>
            <input id="sim-level" type="range" min={dam.minLevel} max={dam.maxLevel} step="0.1" value={chosenLevel} onChange={(event) => setLevel(Number(event.target.value))} />
            <div className="range-value"><span>{format(dam.minLevel)} {dam.unit}</span><span>Full reservoir level {format(dam.maxLevel)} {dam.unit}</span></div>
          </div>
          <div className="control">
            <div className="control-label"><label htmlFor="sim-rain">Scenario rainfall · next 7 days</label><strong>{format(rainTotal, 0)} mm</strong></div>
            <input id="sim-rain" type="range" min="0" max="500" step="5" value={rainTotal} onChange={(event) => setRainTotal(Number(event.target.value))} />
            <div className="range-value"><span>0 mm</span><span>500 mm total</span></div>
          </div>
        </section>

        <div className="sim-layout">
          <div className="sim-main">
            <section className="glass-card">
              <div className="card-head"><div><Eyebrow>SEVEN-DAY SCENARIO</Eyebrow><h2>Water level & flood screening</h2><p>Rainfall scenario is added to your selected starting level using a simple, visible sensitivity assumption.</p></div><span className="tag">NOT ML-BASED</span></div>
              <div className="scenario-banner"><AlertTriangle size={17} /><span>This is an illustrative screen, not a calibrated flood forecast. It does not model catchment routing, releases, river flows, terrain, embankments, or downstream inundation. “Flood signal” below only reflects proximity to the reservoir’s listed full-reservoir level.</span></div>
              <div className="kpi-grid">
                <div className="kpi"><span className="data-label">Screening signal</span><strong className={pressureClass}>{pressure}</strong><p>No flood probability is calculated.</p></div>
                <div className="kpi"><span className="data-label">Simulated level · day 7</span><strong>{format(simulatedLevel)} <small>{dam.unit}</small></strong><p>Starting level plus {format(simulatedRise, 2)} {dam.unit} scenario rise.</p></div>
                <div className="kpi"><span className="data-label">Distance to full level</span><strong>{format(margin)} <small>{dam.unit}</small></strong><p>Compared with listed full-reservoir level.</p></div>
              </div>
              <div className="level-track" aria-label={`Starting fill ${Math.round(fill * 100)} percent, scenario fill ${Math.round(projectedFill * 100)} percent`}>
                <span className="level-pin" style={{ left: `${Math.max(1, fill * 100)}%` }} title="Selected starting level" />
                <span className="level-pin projected" style={{ left: `${Math.max(1, projectedFill * 100)}%` }} title="Scenario day-seven level" />
              </div>
              <div className="track-labels"><span>Min / dead-pool reference</span><span>Full reservoir level</span></div>
              <p className="inline-note">Assumption: 100 mm of scenario rain adds 1.0 ft to the displayed level, capped nowhere. This deliberately simple sensitivity is not estimated from dam-specific hydrology.</p>
            </section>

            <section className="glass-card">
              <div className="card-head"><div><Eyebrow>MODEL REFERENCE · KEPT SEPARATE</Eyebrow><h2>Reservoir forecast for the next 7 days</h2><p>This forecast is shown for context only and does not feed the scenario level or screening signal above.</p></div><span className="tag">{modelForecast?.source?.replace('_', ' ').toUpperCase() ?? 'LOADING'}</span></div>
              {predictionQuery.isLoading ? <p className="inline-note">Loading the latest reservoir forecast…</p> : modelForecast?.predictions.length ? <>
                <div className="forecast-days">{modelForecast.predictions.slice(0, 7).map((point) => <div className="forecast-day" key={point.date}><span>{point.date.slice(5)}</span><strong>{format(point.level)} {dam.unit}</strong><i style={{ opacity: String(Math.min(1, Math.max(0.25, (point.level - dam.minLevel) / range))) }} /></div>)}</div>
                {modelForecastEnd && <p className="inline-note">Day 7 reference: {format(modelForecastEnd.level)} {dam.unit}. As of {modelForecast.asOf}. Source: {modelForecast.source?.replaceAll('_', ' ') ?? 'backend forecast'}.</p>}
              </> : <p className="inline-note">Latest model forecast is unavailable for this reservoir. The user-controlled scenario remains available independently.</p>}
            </section>

            <section className="glass-card">
              <div className="card-head"><div><Eyebrow>AREAS & CROPS TO REVIEW</Eyebrow><h2>Potential downstream exposure</h2><p>These are listed nearby places and affected districts from the reservoir register, not mapped flood extents.</p></div><MapPin size={20} color="#5de1ee" /></div>
              <div className="region-list">
                {[...nearby.map((place) => ({ place, label: 'Nearby place' })), ...affected.map((place) => ({ place, label: 'Listed affected region' }))].map(({ place, label }, index) => <div className="region" key={`${place}-${index}`}><strong>{place}</strong><span>{label} · check official local alerts for actual exposure</span></div>)}
              </div>
              <div className="crop-note"><strong>Crop considerations · generic:</strong> {cropImpact} Crop types and field locations are not mapped in this app.</div>
            </section>

            <section className="glass-card">
              <div className="card-head"><div><Eyebrow>IRRIGATION DELIVERY ARITHMETIC</Eyebrow><h2>Estimate a delivery duration</h2><p>Enter a desired irrigation volume and delivery rate to see the division result.</p></div><ArrowDownToLine size={20} color="#5de1ee" /></div>
              <div className="duration-grid">
                <div className="control"><label htmlFor="irrigation-volume">Desired delivery volume · TMC</label><input id="irrigation-volume" type="number" min="0" step="0.01" placeholder="Enter volume" value={deliveryVolume} onChange={(event) => setDeliveryVolume(event.target.value)} /></div>
                <div className="control"><label htmlFor="irrigation-rate">User-entered delivery rate · TMC/hour</label><input id="irrigation-rate" type="number" min="0.001" step="0.001" placeholder="Enter rate" value={deliveryRate} onChange={(event) => setDeliveryRate(event.target.value)} /></div>
                <div className="duration-result"><span className="data-label">Arithmetic duration · volume ÷ rate</span><strong>{volumeValue > 0 && rateValue > 0 ? `${format(irrigationHours, 1)} hours` : 'Enter volume and rate'}</strong><p>This does not determine a safe gate opening, release schedule, crop requirement, or reservoir target. Use approved operating plans and irrigation authority instructions.</p></div>
              </div>
            </section>
          </div>

          <aside className="map-column">
            <section className="glass-card map-card">
              <div className="card-head"><div><Eyebrow>LOCATION CONTEXT</Eyebrow><h2>{dam.name}</h2><p>{dam.location}</p></div><Waves size={20} color="#5de1ee" /></div>
              <div className="map-viewport" aria-label="Scrollable map around reservoir"><iframe title={`OpenStreetMap around ${dam.name}`} src={iframeUrl} loading="lazy" referrerPolicy="no-referrer" /></div>
              <div className="map-zoom"><input aria-label="Map zoom" type="range" min="7" max="13" value={zoom} onChange={(event) => setZoom(Number(event.target.value))} /><span>ZOOM {zoom}</span></div>
              <p className="map-caption">Scroll the map area or adjust zoom to inspect nearby locations. Map tiles © OpenStreetMap contributors.</p>
            </section>

            <section className="glass-card rain-card">
              <div className="card-head"><div><Eyebrow>RAINFALL REFERENCE</Eyebrow><h2>Recent observed rain</h2></div><CloudRain size={19} color="#5de1ee" /></div>
              {latestRain.length > 0 ? <>
                <div className="rain-list">{latestRain.map((point) => <div className="rain-day" key={point.date}><span>{point.date.slice(5)}</span><strong>{format(point.rainfall_mm, 1)} mm</strong></div>)}</div>
                <p className="inline-note">{format(latestRainTotal, 1)} mm total across the seven latest available days · latest observation {rainfallStamp}. This is historical point rainfall, not a next-week forecast.</p>
              </> : <p className="inline-note">{rainfallQuery.isLoading ? 'Loading local rainfall reference…' : 'No local rainfall reference is available. Enter a scenario total above; it remains user-supplied.'}</p>}
            </section>

            <section className="glass-card">
              <div className="card-head"><div><Eyebrow>COMMUNITY PRECAUTIONS</Eyebrow><h2>General flood cautions</h2></div><ShieldAlert size={19} color="#ffc971" /></div>
              <div className="safety-list">
                <div className="safety-item"><ShieldAlert size={15} /><span>Follow official district and disaster-management alerts; move to a designated safe place when authorities direct it.</span></div>
                <div className="safety-item"><ShieldAlert size={15} /><span>Keep away from swollen streams, spillways, and floodwater; do not walk or drive through moving water.</span></div>
                <div className="safety-item"><ShieldAlert size={15} /><span>Keep medicines, drinking water, documents, phone power, livestock, and essential crop inputs ready to move.</span></div>
                <div className="safety-item"><ShieldAlert size={15} /><span>Do not rely on this simulation for evacuation timing or gate and release decisions.</span></div>
              </div>
              <a className="official-link" href="https://sachet.ndma.gov.in/" target="_blank" rel="noreferrer">Check NDMA SACHET alerts <ExternalLink size={13} /></a>
            </section>
          </aside>
        </div>
        <p className="sim-footnote">Screening output only. A real downstream flood assessment requires verified rainfall forecasts, inflow and release data, reservoir operating rules, river hydraulics, terrain, and local authority review. Never use this interface to issue warnings or operate a dam.</p>
      </>}
    </section>
  </>;
}
