import * as React from "react"

import { cn } from "@/lib/utils"

const Input = React.forwardRef<HTMLInputElement, React.ComponentProps<"input">>(
  ({ className, type, ...props }, ref) => {
    return (
      <input
        type={type}
        className={cn(
          "flex h-9 w-full rounded-lg border-0 bg-field px-3 py-1 text-body text-foreground transition-colors duration-fill file:border-0 file:bg-transparent file:text-body file:font-medium file:text-foreground placeholder:text-faint focus:bg-card focus:shadow-[0_0_0_1px_hsl(var(--line-strong))] focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50",
          className
        )}
        ref={ref}
        {...props}
      />
    )
  }
)
Input.displayName = "Input"

export { Input }
