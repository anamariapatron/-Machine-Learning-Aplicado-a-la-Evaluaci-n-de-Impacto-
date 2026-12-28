-- Se ejecuta después de armar el libro: cambia la numeración de Quarto (capítulo 7)
-- por la del curso (tema 2.2) en ecuaciones y figuras. No hay que correrlo a mano.
local temas, n = {}, 1
for linea in io.lines("_quarto.yml") do
  local m, t = linea:match("^%s*%-%s+modulo%-(%d+)/(%d+)%-")
  if m then n = n + 1; temas[tostring(n)] = m .. "." .. t end
end
for f in io.popen('ls _book/modulo-*/*.html'):lines() do
  local h = io.open(f, "r"); local s = h:read("a"); h:close()
  s = s:gsub("\\tag{(%d+)%.(%d+)}", function(c, k) return "\\tag{" .. (temas[c] or c) .. "." .. k .. "}" end)
  for _, p in ipairs({ "Ecuación", "Figura", "Tabla" }) do
    s = s:gsub("(" .. p .. "[^%d<]-)(%d+)%.(%d+)", function(a, c, k)
      if temas[c] and #a <= #p + 6 then return a .. temas[c] .. "." .. k end end)
    s = s:gsub("(" .. p .. "&nbsp;<span>)(%d+)%.(%d+)", function(a, c, k) return a .. (temas[c] or c) .. "." .. k end)
  end
  h = io.open(f, "w"); h:write(s); h:close()
end
