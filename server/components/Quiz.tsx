"use client";
import { useState } from "react";
import type { QuizItem } from "@/lib/content";

export function Quiz({ items, onAskTutor }: { items: QuizItem[]; onAskTutor: (q: string) => void }) {
  const [picked, setPicked] = useState<Record<number, number>>({});
  const score = Object.entries(picked).filter(([i, c]) => items[+i].answer === c).length;
  return (
    <div className="quiz">
      <p className="muted ui" style={{ margin: 0, fontSize: 14 }}>
        Answer from memory first. {Object.keys(picked).length > 0 && <>Score so far: <b>{score} / {Object.keys(picked).length}</b>. </>}
        Prefer a coach? <button className="btn ghost" style={{ padding: "2px 6px" }} onClick={() => onAskTutor("Quiz me on this chapter, one question at a time.")}>Let the tutor quiz you</button>
      </p>
      {items.map((q, i) => {
        const p = picked[i];
        return (
          <div className="q" key={i}>
            <h3>{i + 1}. {q.q}</h3>
            <div className="choices">
              {q.choices.map((c, j) => (
                <button
                  key={j}
                  className={`choice ${p !== undefined && j === q.answer ? "right" : ""} ${p === j && j !== q.answer ? "wrong" : ""}`}
                  disabled={p !== undefined}
                  onClick={() => setPicked((s) => ({ ...s, [i]: j }))}
                >
                  {c}
                </button>
              ))}
            </div>
            {p !== undefined && (
              <div className="why">
                {p === q.answer ? "Right. " : "Not quite. "}{q.why}{" "}
                {p !== q.answer && <button className="btn ghost" style={{ padding: "2px 6px" }} onClick={() => onAskTutor(`I answered "${q.choices[p]}" to "${q.q}" and the right answer is "${q.choices[q.answer]}". Help me see where my reasoning went wrong.`)}>Talk it through</button>}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
