import "./daybars.css";

// A small column chart: one bar per day. Values are always printed above each bar.
export default function DayBars({ days, tone = "bad", unit = "alert" }) {
  const max = Math.max(1, ...days.map((day) => day.count));
  const total = days.reduce((sum, day) => sum + day.count, 0);
  const summary = `${total} ${unit}${total === 1 ? "" : "s"} in the last ${days.length} days. ${days
    .map((day) => `${day.short}: ${day.count}`)
    .join(", ")}.`;

  return (
    <div className="daybars" data-tone={tone} role="img" aria-label={summary}>
      {days.map((day, index) => (
        <div className={index === days.length - 1 ? "daybar is-today" : "daybar"} key={day.key} title={`${day.label}: ${day.count}`}>
          <span className="daybar-value">{day.count}</span>
          <span className="daybar-track">
            <i style={{ height: `${day.count === 0 ? 0 : Math.max(6, (day.count / max) * 100)}%` }} />
          </span>
          <span className="daybar-day">{day.short}</span>
        </div>
      ))}
    </div>
  );
}
