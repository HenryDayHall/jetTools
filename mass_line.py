# coding: utf-8
def draw_mass_line(ax, value, text_height=0.1):
    colour = 'k'
    ylims = ax.get_ylim()
    line = ax.axvline(value, 0, 1, color=colour)
    
    text_y = (ylims[1] - ylims[0])*text_height + ylims[0]
    text_x = value*0.96
    text = ax.text(text_x, text_y, f"{value} GeV", color=colour, ha='center', va='center', rotation='vertical')
    return line, text
    
    
