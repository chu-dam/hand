import { jointLabel, peakJoint, torqueRelationship } from "../ros/yzDiagnostics";
import type { YzHoldDiagnostics } from "../ros/yzDiagnostics";

export function YzTorqueDiagnostics({ data, nowMs = Date.now() }: {
  data?: YzHoldDiagnostics | null;
  nowMs?: number;
}) {
  if (!data || nowMs - data.receivedAtMs > 1000) {
    return <small>YZ torque diagnostics · {data ? "STALE" : "WAIT DATA"}</small>;
  }
  const signed = (value: number, digits = 4) => `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;
  const speedValid = data.velocityValid && data.jointStateAge >= 0 && data.jointStateAge < 0.1;
  const metrics = [
    { label: "YZ allocated |τ|max", values: data.requestedTorques, unit: "N·m", valid: true },
    { label: "YZ Δτ after limits", values: data.appliedTorques, unit: "N·m", valid: true },
    { label: "Final command |τ|max", values: data.commandedEfforts, unit: "N·m", valid: true },
    { label: "Encoder |q̇|max", values: data.jointVelocities.map(v => v * 180 / Math.PI), unit: "°/s", valid: speedValid },
  ];
  return <div className="yz-torque-diagnostics">
    <small>YZ torque diagnostics · {data.active ? "ACTIVE" : "NO YZ CORRECTION"}
      {data.jointStateAge >= 0 ? ` · JointState ${(data.jointStateAge * 1000).toFixed(0)} ms` : " · No JointState"}</small>
    <div className="rotation-debug-grid">
      {metrics.map(({ label, values, unit, valid }) => {
        const peak = peakJoint(values);
        return <div key={label}><span>{label}</span>
          <strong>{valid ? `${Math.abs(peak.value).toFixed(unit === "N·m" ? 4 : 2)} ${unit}` : "Unavailable"}</strong>
          {valid && <small>{jointLabel(peak.index)}</small>}
        </div>;
      })}
    </div>
    {data.targetOffset && data.targetOffsetLimit !== undefined ? <>
      <small>PD correction: {(Math.hypot(...data.targetOffset)*1000).toFixed(3)} / {(data.targetOffsetLimit*1000).toFixed(3)} mm
        {data.targetOffsetLimited ? " · CLAMPED" : ""}</small>
      <small>PD Y/Z: {data.targetOffset.map(v => `${v >= 0 ? "+" : ""}${(v*1000).toFixed(3)}`).join(" / ")} mm
</small>
    </> : <small>PD correction diagnostics unavailable</small>}
    {data.ringJ1 ? <div className="yz-ring-focus">
      <strong>Ring · joint_4_1</strong>
      <small>{torqueRelationship(data.ringJ1.graspTorque, data.appliedTorques[12])}</small>
      <div className="rotation-debug-grid">
        <div><span>Grasp component JᵀF</span><strong>{signed(data.ringJ1.graspTorque)} N·m</strong></div>
        <div><span>YZ increment after limits</span><strong>{signed(data.appliedTorques[12])} N·m</strong></div>
        <div><span>Final command without YZ</span><strong>{signed(data.commandedEfforts[12]-data.appliedTorques[12])} N·m</strong></div>
        <div><span>Final command with YZ</span><strong>{signed(data.commandedEfforts[12])} N·m</strong></div>
      </div>
      <small>IK Δq: {signed(data.ringJ1.deltaQ*180/Math.PI, 3)}°
        {` · Encoder speed: ${speedValid ? `${signed(data.jointVelocities[12]*180/Math.PI, 2)}°/s` : "Unavailable"}`}</small>
      <small>IK tip contribution Y/Z: {signed(data.ringJ1.dyDq*data.ringJ1.deltaQ*1000, 3)} / {signed(data.ringJ1.dzDq*data.ringJ1.deltaQ*1000, 3)} mm</small>
      <small>Kinematic contribution, not measured object motion.</small>
    </div> : <small>Ring J1 decomposition unavailable</small>}
    <details><summary>20 joint values</summary>
      <div className="yz-torque-table-scroll"><table className="yz-torque-table">
        <thead><tr><th>Joint</th><th>YZ allocated<br />N·m</th><th>YZ after limits<br />N·m</th><th>Final command<br />N·m</th><th>Encoder speed<br />°/s</th></tr></thead>
        <tbody>{data.commandedEfforts.map((effort, i) => <tr key={i}>
          <td>{jointLabel(i)}</td><td>{data.requestedTorques[i].toFixed(4)}</td>
          <td>{data.appliedTorques[i].toFixed(4)}</td><td>{effort.toFixed(4)}</td>
          <td>{speedValid ? (data.jointVelocities[i] * 180 / Math.PI).toFixed(2) : "—"}</td>
        </tr>)}</tbody>
      </table></div>
    </details>
    <small>Torque commands, not measured torque. Encoder speed is filtered.</small>
  </div>;
}
