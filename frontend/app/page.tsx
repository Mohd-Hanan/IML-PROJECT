import Link from "next/link";
import { ArrowRight, Database, ScanLine, ScatterChart } from "lucide-react";

export default function Home() {
  return (
    <>
      <div className="crumb">
        Workspace <span>/</span> Home
      </div>
      <div className="hero">
        <div className="hero-copy">
          <h1>
            Customer
            <br />
            <em>segmentation</em>
          </h1>
          <p>
            Explore how your customers earn and spend. Use K-Means to find
            groups with similar profiles.
          </p>
          <Link href="/dataset" className="button">
            Open dataset <ArrowRight size={17} />
          </Link>
        </div>
        <div
          className="constellation"
          role="img"
          aria-label="Illustration of three groups of customer observations"
        >
          {Array.from({ length: 132 }, (_, i) => {
            const group = i % 3,
              t = i * 2.39996,
              r = Math.sqrt(i / 132);
            const x = [31, 65, 61][group] + 21 * r * Math.cos(t),
              y = [52, 29, 76][group] + 19 * r * Math.sin(t);
            return (
              <i
                key={i}
                className={"star s" + group}
                style={{ left: x + "%", top: y + "%" }}
              />
            );
          })}
        </div>
      </div>
      <section>
        <h2>Workspace overview</h2>
        <div className="tiles">
          <article>
            <Database />
            <h3>Prepare your dataset</h3>
            <p>
              Upload a CSV or explore the 100-customer sample. Review columns
              and choose the features to include.
            </p>
            <Link href="/dataset">
              Manage dataset <ArrowRight size={15} />
            </Link>
          </article>
          <article>
            <ScatterChart />
            <h3>Explore your segments</h3>
            <p>
              Compare cluster counts, inspect customer groups on a scatter plot,
              and download the assignments.
            </p>
            <Link href="/results">
              View results <ArrowRight size={15} />
            </Link>
          </article>
        </div>
      </section>
      <section className="method">
        <ScanLine />
        <div>
          <h3>How grouping works</h3>
          <p>
            K-Means groups customers by distance on the selected, scaled
            features. Each persona describes the average profile of its group.
          </p>
        </div>
      </section>
    </>
  );
}
