import React from "react";
import styles from "./Card.module.css";

export interface CardProps extends React.HTMLAttributes<HTMLDivElement> {
  interactive?: boolean;
  accentGlow?: boolean;
  padding?: "sm" | "md" | "lg";
}

export const Card: React.FC<CardProps> = ({
  interactive = false,
  accentGlow = false,
  padding = "md",
  className = "",
  children,
  ...rest
}) => {
  const classes = [
    styles.card,
    styles[`pad-${padding}`],
    interactive ? styles.interactive : "",
    accentGlow ? styles.accentGlow : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div className={classes} {...rest}>
      {children}
    </div>
  );
};
