import React from "react";
import { Skeleton } from "@lumo/ui";

export default function RootLoading() {
  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        gap: "1.25rem",
        padding: "2rem 0",
      }}
      aria-busy="true"
      aria-label="Loading LUMO interface"
    >
      <Skeleton width="280px" height="2.25rem" />
      <Skeleton width="100%" height="6rem" borderRadius="12px" />
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fill, minmax(280px, 1fr))",
          gap: "1rem",
        }}
      >
        <Skeleton height="160px" borderRadius="16px" />
        <Skeleton height="160px" borderRadius="16px" />
        <Skeleton height="160px" borderRadius="16px" />
      </div>
    </div>
  );
}
