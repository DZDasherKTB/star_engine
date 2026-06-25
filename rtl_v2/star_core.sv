// star_core.sv v5 — Single always_ff, no multiple drivers
// IIT Jammu 2026
`timescale 1ns/1ps

module star_core #(
    parameter int N_MAX=128, D_MAX=64, T=8, DATA_W=16, ACC_W=32, FRAC=8
)(
    input  logic clk, rst_n,
    input  logic [15:0] cfg_N, cfg_D,
    input  logic [3:0]  cfg_scale_shift,
    input  logic cfg_causal, start,
    output logic busy, done,
    input  logic signed [DATA_W-1:0] Q_MEM [0:N_MAX*D_MAX-1],
    input  logic signed [DATA_W-1:0] K_MEM [0:N_MAX*D_MAX-1],
    input  logic signed [DATA_W-1:0] V_MEM [0:N_MAX*D_MAX-1],
    output logic signed [DATA_W-1:0] O_MEM [0:N_MAX*D_MAX-1],
    output logic [63:0] stat_rd_bytes, stat_wr_bytes, stat_cycles, stat_mac_ops,
                        stat_score_tiles, stat_pv_tiles
);
    logic [7:0] exp_lut [0:256];
    initial begin
        exp_lut[0]=8'd0;
        exp_lut[1]=8'd0;
        exp_lut[2]=8'd0;
        exp_lut[3]=8'd0;
        exp_lut[4]=8'd0;
        exp_lut[5]=8'd0;
        exp_lut[6]=8'd0;
        exp_lut[7]=8'd0;
        exp_lut[8]=8'd0;
        exp_lut[9]=8'd0;
        exp_lut[10]=8'd0;
        exp_lut[11]=8'd0;
        exp_lut[12]=8'd0;
        exp_lut[13]=8'd0;
        exp_lut[14]=8'd0;
        exp_lut[15]=8'd0;
        exp_lut[16]=8'd0;
        exp_lut[17]=8'd0;
        exp_lut[18]=8'd0;
        exp_lut[19]=8'd0;
        exp_lut[20]=8'd0;
        exp_lut[21]=8'd0;
        exp_lut[22]=8'd0;
        exp_lut[23]=8'd0;
        exp_lut[24]=8'd0;
        exp_lut[25]=8'd0;
        exp_lut[26]=8'd0;
        exp_lut[27]=8'd0;
        exp_lut[28]=8'd0;
        exp_lut[29]=8'd0;
        exp_lut[30]=8'd0;
        exp_lut[31]=8'd0;
        exp_lut[32]=8'd0;
        exp_lut[33]=8'd0;
        exp_lut[34]=8'd0;
        exp_lut[35]=8'd0;
        exp_lut[36]=8'd0;
        exp_lut[37]=8'd0;
        exp_lut[38]=8'd0;
        exp_lut[39]=8'd0;
        exp_lut[40]=8'd0;
        exp_lut[41]=8'd0;
        exp_lut[42]=8'd0;
        exp_lut[43]=8'd0;
        exp_lut[44]=8'd0;
        exp_lut[45]=8'd0;
        exp_lut[46]=8'd0;
        exp_lut[47]=8'd0;
        exp_lut[48]=8'd0;
        exp_lut[49]=8'd0;
        exp_lut[50]=8'd0;
        exp_lut[51]=8'd0;
        exp_lut[52]=8'd0;
        exp_lut[53]=8'd0;
        exp_lut[54]=8'd0;
        exp_lut[55]=8'd0;
        exp_lut[56]=8'd0;
        exp_lut[57]=8'd1;
        exp_lut[58]=8'd1;
        exp_lut[59]=8'd1;
        exp_lut[60]=8'd1;
        exp_lut[61]=8'd1;
        exp_lut[62]=8'd1;
        exp_lut[63]=8'd1;
        exp_lut[64]=8'd1;
        exp_lut[65]=8'd1;
        exp_lut[66]=8'd1;
        exp_lut[67]=8'd1;
        exp_lut[68]=8'd1;
        exp_lut[69]=8'd1;
        exp_lut[70]=8'd1;
        exp_lut[71]=8'd1;
        exp_lut[72]=8'd1;
        exp_lut[73]=8'd1;
        exp_lut[74]=8'd1;
        exp_lut[75]=8'd1;
        exp_lut[76]=8'd1;
        exp_lut[77]=8'd1;
        exp_lut[78]=8'd1;
        exp_lut[79]=8'd1;
        exp_lut[80]=8'd1;
        exp_lut[81]=8'd1;
        exp_lut[82]=8'd1;
        exp_lut[83]=8'd1;
        exp_lut[84]=8'd1;
        exp_lut[85]=8'd1;
        exp_lut[86]=8'd1;
        exp_lut[87]=8'd1;
        exp_lut[88]=8'd1;
        exp_lut[89]=8'd1;
        exp_lut[90]=8'd1;
        exp_lut[91]=8'd1;
        exp_lut[92]=8'd2;
        exp_lut[93]=8'd2;
        exp_lut[94]=8'd2;
        exp_lut[95]=8'd2;
        exp_lut[96]=8'd2;
        exp_lut[97]=8'd2;
        exp_lut[98]=8'd2;
        exp_lut[99]=8'd2;
        exp_lut[100]=8'd2;
        exp_lut[101]=8'd2;
        exp_lut[102]=8'd2;
        exp_lut[103]=8'd2;
        exp_lut[104]=8'd2;
        exp_lut[105]=8'd2;
        exp_lut[106]=8'd2;
        exp_lut[107]=8'd2;
        exp_lut[108]=8'd3;
        exp_lut[109]=8'd3;
        exp_lut[110]=8'd3;
        exp_lut[111]=8'd3;
        exp_lut[112]=8'd3;
        exp_lut[113]=8'd3;
        exp_lut[114]=8'd3;
        exp_lut[115]=8'd3;
        exp_lut[116]=8'd3;
        exp_lut[117]=8'd3;
        exp_lut[118]=8'd3;
        exp_lut[119]=8'd4;
        exp_lut[120]=8'd4;
        exp_lut[121]=8'd4;
        exp_lut[122]=8'd4;
        exp_lut[123]=8'd4;
        exp_lut[124]=8'd4;
        exp_lut[125]=8'd4;
        exp_lut[126]=8'd4;
        exp_lut[127]=8'd5;
        exp_lut[128]=8'd5;
        exp_lut[129]=8'd5;
        exp_lut[130]=8'd5;
        exp_lut[131]=8'd5;
        exp_lut[132]=8'd5;
        exp_lut[133]=8'd5;
        exp_lut[134]=8'd6;
        exp_lut[135]=8'd6;
        exp_lut[136]=8'd6;
        exp_lut[137]=8'd6;
        exp_lut[138]=8'd6;
        exp_lut[139]=8'd7;
        exp_lut[140]=8'd7;
        exp_lut[141]=8'd7;
        exp_lut[142]=8'd7;
        exp_lut[143]=8'd7;
        exp_lut[144]=8'd8;
        exp_lut[145]=8'd8;
        exp_lut[146]=8'd8;
        exp_lut[147]=8'd8;
        exp_lut[148]=8'd9;
        exp_lut[149]=8'd9;
        exp_lut[150]=8'd9;
        exp_lut[151]=8'd10;
        exp_lut[152]=8'd10;
        exp_lut[153]=8'd10;
        exp_lut[154]=8'd11;
        exp_lut[155]=8'd11;
        exp_lut[156]=8'd11;
        exp_lut[157]=8'd12;
        exp_lut[158]=8'd12;
        exp_lut[159]=8'd12;
        exp_lut[160]=8'd13;
        exp_lut[161]=8'd13;
        exp_lut[162]=8'd14;
        exp_lut[163]=8'd14;
        exp_lut[164]=8'd14;
        exp_lut[165]=8'd15;
        exp_lut[166]=8'd15;
        exp_lut[167]=8'd16;
        exp_lut[168]=8'd16;
        exp_lut[169]=8'd17;
        exp_lut[170]=8'd17;
        exp_lut[171]=8'd18;
        exp_lut[172]=8'd19;
        exp_lut[173]=8'd19;
        exp_lut[174]=8'd20;
        exp_lut[175]=8'd20;
        exp_lut[176]=8'd21;
        exp_lut[177]=8'd22;
        exp_lut[178]=8'd22;
        exp_lut[179]=8'd23;
        exp_lut[180]=8'd24;
        exp_lut[181]=8'd25;
        exp_lut[182]=8'd25;
        exp_lut[183]=8'd26;
        exp_lut[184]=8'd27;
        exp_lut[185]=8'd28;
        exp_lut[186]=8'd29;
        exp_lut[187]=8'd30;
        exp_lut[188]=8'd31;
        exp_lut[189]=8'd32;
        exp_lut[190]=8'd33;
        exp_lut[191]=8'd34;
        exp_lut[192]=8'd35;
        exp_lut[193]=8'd36;
        exp_lut[194]=8'd37;
        exp_lut[195]=8'd38;
        exp_lut[196]=8'd39;
        exp_lut[197]=8'd41;
        exp_lut[198]=8'd42;
        exp_lut[199]=8'd43;
        exp_lut[200]=8'd44;
        exp_lut[201]=8'd46;
        exp_lut[202]=8'd47;
        exp_lut[203]=8'd49;
        exp_lut[204]=8'd50;
        exp_lut[205]=8'd52;
        exp_lut[206]=8'd54;
        exp_lut[207]=8'd55;
        exp_lut[208]=8'd57;
        exp_lut[209]=8'd59;
        exp_lut[210]=8'd61;
        exp_lut[211]=8'd63;
        exp_lut[212]=8'd65;
        exp_lut[213]=8'd67;
        exp_lut[214]=8'd69;
        exp_lut[215]=8'd71;
        exp_lut[216]=8'd73;
        exp_lut[217]=8'd76;
        exp_lut[218]=8'd78;
        exp_lut[219]=8'd81;
        exp_lut[220]=8'd83;
        exp_lut[221]=8'd86;
        exp_lut[222]=8'd88;
        exp_lut[223]=8'd91;
        exp_lut[224]=8'd94;
        exp_lut[225]=8'd97;
        exp_lut[226]=8'd100;
        exp_lut[227]=8'd103;
        exp_lut[228]=8'd107;
        exp_lut[229]=8'd110;
        exp_lut[230]=8'd114;
        exp_lut[231]=8'd117;
        exp_lut[232]=8'd121;
        exp_lut[233]=8'd125;
        exp_lut[234]=8'd129;
        exp_lut[235]=8'd133;
        exp_lut[236]=8'd137;
        exp_lut[237]=8'd141;
        exp_lut[238]=8'd146;
        exp_lut[239]=8'd150;
        exp_lut[240]=8'd155;
        exp_lut[241]=8'd160;
        exp_lut[242]=8'd165;
        exp_lut[243]=8'd171;
        exp_lut[244]=8'd176;
        exp_lut[245]=8'd182;
        exp_lut[246]=8'd187;
        exp_lut[247]=8'd193;
        exp_lut[248]=8'd199;
        exp_lut[249]=8'd206;
        exp_lut[250]=8'd212;
        exp_lut[251]=8'd219;
        exp_lut[252]=8'd226;
        exp_lut[253]=8'd233;
        exp_lut[254]=8'd240;
        exp_lut[255]=8'd248;
        exp_lut[256]=8'd255;
    end
    function automatic logic [8:0] lut_exp(input logic signed [15:0] xin);
        logic signed [15:0] xc; logic [15:0] off; logic [7:0] idx;
        if($signed(xin)>=16'sd0) return 9'd256;
        xc=($signed(xin)<-16'sd2048)?-16'sd2048:xin;
        off=16'($signed(xc)+16'sd2048); idx=off[10:3];
        return {1'b0,exp_lut[idx]};
    endfunction

    localparam int TT=T*T, TD=T*D_MAX;
    logic signed [ACC_W-1:0] score[0:TT-1];
    logic        [8:0]       prob [0:TT-1];  // 0..256, 9-bit
    logic signed [ACC_W-1:0] O_acc[0:TD-1];  // Q8.8 accumulated
    logic signed [ACC_W-1:0] m_run[0:T-1];
    logic        [ACC_W-1:0] l_run[0:T-1];
    logic signed [ACC_W-1:0] m_new[0:T-1];
    logic        [8:0]       rescale[0:T-1]; // 9-bit, 0..256

    typedef enum logic[3:0] {
        S_IDLE=0,S_SCORE=1,S_SMAX_MAX=2,S_SMAX_PROB=3,S_SMAX_UPD=4,
        S_PV_MAC=5,S_NEXT_J=6,S_NORM=7,S_WRITE_O=8,S_NEXT_I=9,S_DONE=10
    } state_t;
    state_t state;
    logic [15:0] i_tile,j_tile,mac_k,exp_col;

    always_ff @(posedge clk) begin : core
        if(!rst_n) begin
            state<=S_IDLE; busy<=0; done<=0;
            i_tile<='0; j_tile<='0; mac_k<='0; exp_col<='0;
            stat_rd_bytes<='0; stat_wr_bytes<='0;
            stat_cycles<='0; stat_mac_ops<='0;
            stat_score_tiles<='0; stat_pv_tiles<='0;
            for(int r=0;r<T;r++) begin
                m_run[r]<=32'sh80000000; l_run[r]<='0;
                m_new[r]<='0; rescale[r]<='0;
            end
            for(int i=0;i<TT;i++) begin score[i]='0; prob[i]='0; end
            for(int i=0;i<TD;i++) O_acc[i]='0;
        end else begin
            done<=0;
            if(busy) stat_cycles<=stat_cycles+1;
            case(state)
                S_IDLE: if(start) begin
                    busy<=1; i_tile<='0; j_tile<='0; mac_k<='0;
                    for(int r=0;r<T;r++) begin m_run[r]<=32'sh80000000; l_run[r]<='0; end
                    for(int r=0;r<T;r++) for(int d=0;d<D_MAX;d++) O_acc[r*D_MAX+d]<='0;
                    state<=S_SCORE;
                end
                S_SCORE: begin
                    for(int r=0;r<T;r++) for(int c=0;c<T;c++) begin
                        automatic logic[15:0] qr=i_tile+16'(r), kc=j_tile+16'(c);
                        automatic logic signed[2*DATA_W-1:0] prod=
                            $signed(Q_MEM[qr*D_MAX+mac_k])*$signed(K_MEM[kc*D_MAX+mac_k]);
                        automatic logic signed[ACC_W:0] se;
                        if(mac_k=='0) begin
                            if(cfg_causal && kc>qr) score[r*T+c]<=32'sh80000000;
                            else score[r*T+c]<=ACC_W'(signed'(prod));
                        end else if(score[r*T+c]!=32'sh80000000) begin
                            se={score[r*T+c][ACC_W-1],score[r*T+c]}+{prod[2*DATA_W-1],ACC_W'(signed'(prod))};
                            score[r*T+c]<=(se[ACC_W]!=se[ACC_W-1])?
                                (se[ACC_W]?{1'b1,{(ACC_W-1){1'b0}}}:{1'b0,{(ACC_W-1){1'b1}}}):se[ACC_W-1:0];
                        end
                    end
                    stat_mac_ops<=stat_mac_ops+64'(T*T);
                    stat_rd_bytes<=stat_rd_bytes+64'(T)*2*(DATA_W/8);
                    mac_k<=mac_k+1;
                    if(mac_k==cfg_D-1) begin
                        mac_k<='0;
                        for(int r=0;r<T;r++) for(int c=0;c<T;c++)
                            if(score[r*T+c]!=32'sh80000000) score[r*T+c]<=score[r*T+c]>>>cfg_scale_shift;
                        stat_score_tiles<=stat_score_tiles+1; exp_col<='0; state<=S_SMAX_MAX;
                    end
                end
                S_SMAX_MAX: begin
                    for(int r=0;r<T;r++) begin
                        automatic logic signed[ACC_W-1:0] tm=32'sh80000000;
                        for(int c=0;c<T;c++)
                            if($signed(score[r*T+c])>$signed(tm)) tm=score[r*T+c];
                        begin
                            automatic logic signed[ACC_W-1:0] mn=($signed(m_run[r])>$signed(tm))?m_run[r]:tm;
                            automatic logic signed[15:0] dq=16'(signed'(m_run[r]-mn)>>>FRAC);
                            m_new[r]<=mn; rescale[r]<=lut_exp(dq);
                        end
                    end
                    state<=S_SMAX_PROB;
                end
                S_SMAX_PROB: begin
                    for(int r=0;r<T;r++) begin
                        automatic logic signed[15:0] sq=16'(signed'(score[r*T+exp_col])>>>FRAC);
                        automatic logic signed[15:0] mq=16'(signed'(m_new[r])>>>FRAC);
                        prob[r*T+exp_col]<=(score[r*T+exp_col]==32'sh80000000)?9'd0:lut_exp(sq-mq);
                    end
                    if(exp_col==16'(T-1)) begin exp_col<='0; state<=S_SMAX_UPD; end
                    else exp_col<=exp_col+1;
                end
                S_SMAX_UPD: begin
                    for(int r=0;r<T;r++) begin
                        automatic logic[ACC_W-1:0] ps='0;
                        for(int c=0;c<T;c++) ps+=ACC_W'(prob[r*T+c]);
                        l_run[r]<=({1'b0,rescale[r]}*l_run[r]>>8)+ps;
                        for(int d=0;d<D_MAX;d++) begin
                            automatic logic signed[39:0] rp=$signed({1'b0,rescale[r]})*$signed(O_acc[r*D_MAX+d]);
                            O_acc[r*D_MAX+d]=rp[39:8];
                        end
                        m_run[r]<=m_new[r];
                    end
                    state<=S_PV_MAC;
                end
                S_PV_MAC: begin
                    for(int r=0;r<T;r++) for(int d=0;d<D_MAX;d++) begin
                        automatic logic signed[ACC_W-1:0] pvs='0;
                        for(int c=0;c<T;c++) begin
                            automatic logic signed[25:0] pvp=
                                $signed({1'b0,prob[r*T+c]})*$signed(V_MEM[(j_tile+16'(c))*D_MAX+16'(d)]);
                            pvs+=ACC_W'(pvp>>>8);
                        end
                        O_acc[r*D_MAX+d] = O_acc[r*D_MAX+d]+pvs;
                    end
                    stat_rd_bytes<=stat_rd_bytes+64'(T)*cfg_D*(DATA_W/8);
                    stat_mac_ops<=stat_mac_ops+64'(T)*64'(T)*cfg_D;
                    stat_pv_tiles<=stat_pv_tiles+1; state<=S_NEXT_J;
                end
                S_NEXT_J: begin
                    if(j_tile+16'(T)<cfg_N) begin j_tile<=j_tile+16'(T); mac_k<='0; state<=S_SCORE; end
                    else begin j_tile<='0; state<=S_NORM; end
                end
                S_NORM: begin
                    for(int r=0;r<T;r++) for(int d=0;d<D_MAX;d++)
                        if(l_run[r]>0)
                            O_acc[r*D_MAX+d]=($signed(O_acc[r*D_MAX+d])<<<8)/$signed({1'b0,l_run[r]});
                    state<=S_WRITE_O;
                end
                S_WRITE_O: begin
                    for(int r=0;r<T;r++) for(int d=0;d<D_MAX;d++)
                        if((i_tile+16'(r))<cfg_N && 16'(d)<cfg_D)
                            O_MEM[(i_tile+16'(r))*D_MAX+16'(d)] = 16'(signed'(O_acc[r*D_MAX+d][DATA_W-1:0]));
                    stat_wr_bytes<=stat_wr_bytes+64'(T)*cfg_D*(DATA_W/8);
                    state<=S_NEXT_I;
                end
                S_NEXT_I: begin
                    if(i_tile+16'(T)<cfg_N) begin
                        i_tile<=i_tile+16'(T); j_tile<='0; mac_k<='0;
                        for(int r=0;r<T;r++) begin m_run[r]<=32'sh80000000; l_run[r]<='0; end
                        for(int r=0;r<T;r++) for(int d=0;d<D_MAX;d++) O_acc[r*D_MAX+d]<='0;
                        state<=S_SCORE;
                    end else state<=S_DONE;
                end
                S_DONE: begin done<=1; busy<=0; state<=S_IDLE; end
                default: state<=S_IDLE;
            endcase
        end
    end
    initial for(int i=0;i<N_MAX*D_MAX;i++) O_MEM[i]='0;
endmodule