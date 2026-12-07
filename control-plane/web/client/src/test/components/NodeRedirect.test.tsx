import { render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes, useLocation } from "react-router";
import { describe, expect, it } from "vitest";
import { NodeRedirect } from "@/components/NodeRedirect";

function Where() {
  const { pathname, search } = useLocation();
  return <p>{`${pathname}${search}`}</p>;
}

function at(url: string) {
  render(
    <MemoryRouter initialEntries={[url]}>
      <Routes>
        <Route path="/nodes/:nodeId" element={<NodeRedirect />} />
        <Route path="/agents" element={<Where />} />
      </Routes>
    </MemoryRouter>,
  );
  return screen.getByText(/^\/agents/).textContent;
}

describe("NodeRedirect", () => {
  it("lands on the node's page in Agents", () => {
    expect(at("/nodes/billing-agent")).toBe("/agents?node=billing-agent");
  });

  it("keeps the query string and encodes the id", () => {
    expect(at("/nodes/a%20b?window=7d")).toBe("/agents?window=7d&node=a+b");
  });
});
