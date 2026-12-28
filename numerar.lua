-- Se ejecuta después de armar el libro: cambia la numeración de Quarto (capítulo 7)
-- por la del curso (tema 2.2) en ecuaciones y figuras. No hay que correrlo a mano.
local temas, n = {}, 1
for linea in io.lines("_quarto.yml") do
  local m, t = linea:match("^%s*%-%s+modulo%-(%d+)/(%d+)%-")
  if m then n = n + 1; temas[tostring(n)] = m .. "." .. t end
end
for f in io.popen('ls _book/*.html _book/modulo-*/*.html'):lines() do
  local h = io.open(f, "r"); local s = h:read("a"); h:close()
  s = s:gsub("\\tag{(%d+)%.(%d+)}", function(c, k) return "\\tag{" .. (temas[c] or c) .. "." .. k .. "}" end)
  for _, p in ipairs({ "Ecuación", "Figura", "Tabla" }) do
    s = s:gsub("(" .. p .. "[^%d<]-)(%d+)%.(%d+)", function(a, c, k)
      if temas[c] and #a <= #p + 6 then return a .. temas[c] .. "." .. k end end)
    s = s:gsub("(" .. p .. "&nbsp;<span>)(%d+)%.(%d+)", function(a, c, k) return a .. (temas[c] or c) .. "." .. k end)
  end
  -- Panel izquierdo: "Módulo 1. Título" pasa a "1. Título", y la portada se llama "Inicio"
  s = s:gsub('(<nav id="quarto%-sidebar".-</nav>)', function(nav)
    nav = nav:gsub('(<span class="menu%-text">)Módulo (%d+%.)', "%1%2")
    -- la segunda vez que aparece el título del libro en el panel es el enlace a la portada
    local menu = nav:find('sidebar-menu-container', 1, true)
    return nav:sub(1, menu) .. nav:sub(menu + 1):gsub("Evaluación de Impacto con Machine Learning", "Inicio", 1)
  end)
  h = io.open(f, "w"); h:write(s); h:close()
end
